#!/usr/bin/env python3
"""su2ed on the CPU: the plan of su2ed_gpu (built by the same code, host addresses instead of device pointers), executed
by C/OpenMP code generated and compiled through edc.compile_source.  Every GEMM calls the ILP64 dgemm of the OpenBLAS
bundled with NumPy, found at run time and passed to the C code as a function address (no link step, no extra package);
OpenBLAS runs single-threaded inside the OpenMP loop.  Relayouts, zero fills and the Lanczos vector operations are C/OpenMP
too (no NumPy temporaries).

    python explore/su2ed/su2ed_cpu.py A1x A1y A2x A2y S [K|-] [maxit|steps:N]   ground state (two-vector Lanczos), one JSON line
"""
import ctypes, glob, json, math, os, platform, re, resource, sys, time
import numpy as np
import scipy.sparse as _sp
from scipy.linalg import eigvalsh_tridiagonal
from scipy.sparse.csgraph import connected_components as _cc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import edc
import su2ed_gpu as G

_SRC = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#ifdef SU2_FP32
typedef float real_t;
#else
typedef double real_t;
#endif
typedef void (*gemm64_t)(const char*, const char*, const int64_t*, const int64_t*, const int64_t*, const real_t*,
                         const real_t*, const int64_t*, const real_t*, const int64_t*, const real_t*, real_t*, const int64_t*);
typedef void (*gemm32_t)(const char*, const char*, const int*, const int*, const int*, const real_t*,
                         const real_t*, const int*, const real_t*, const int*, const real_t*, real_t*, const int*);
static inline void call_blas(void* fp, int lp64, char a, char b, int64_t m, int64_t n, int64_t k,
                             double al, const real_t* A, int64_t lda, const real_t* B, int64_t ldb,
                             double be, real_t* C, int64_t ldc) {
    real_t ral = (real_t)al, rbe = (real_t)be;
    if (lp64) {
        int mi = (int)m, ni = (int)n, ki = (int)k, ldai = (int)lda, ldbi = (int)ldb, ldci = (int)ldc;
        ((gemm32_t)fp)(&a, &b, &mi, &ni, &ki, &ral, A, &ldai, B, &ldbi, &rbe, C, &ldci);
    } else {
        ((gemm64_t)fp)(&a, &b, &m, &n, &k, &ral, A, &lda, B, &ldb, &rbe, C, &ldc);
    }
}
/* column-major C = al op(A) op(B) + be C without a library call.  variant 0: plain triple loop (any ta, tb);
   1: the plan's two forms with OpenMP simd inner loops (ta=1 tb=0: dot of contiguous columns; ta=0 tb=0: axpy);
   2: ta=1 tb=0 with four output columns at a time (one load of A feeds four scalar FMA chains), ta=0 tb=0 as in 1. */
static void gemm_plain(int ta, int tb, int64_t m, int64_t n, int64_t k, double al, const real_t* __restrict__ A, int64_t lda,
                       const real_t* __restrict__ B, int64_t ldb, double be, real_t* __restrict__ C, int64_t ldc) {
    real_t ral = (real_t)al, rbe = (real_t)be;
    for (int64_t j = 0; j < n; j++)
        for (int64_t i = 0; i < m; i++) {
            real_t s = (real_t)0.0;
            for (int64_t p = 0; p < k; p++)
                s += (ta ? A[p + i * lda] : A[i + p * lda]) * (tb ? B[j + p * ldb] : B[p + j * ldb]);
            C[i + j * ldc] = be == 0.0 ? ral * s : ral * s + rbe * C[i + j * ldc];
        }
}
static void gemm_nn_axpy(int64_t m, int64_t n, int64_t k, double al, const real_t* __restrict__ A, int64_t lda, const real_t* __restrict__ B,
                         int64_t ldb, double be, real_t* __restrict__ C, int64_t ldc) {
    real_t ral = (real_t)al, rbe = (real_t)be;
    for (int64_t j = 0; j < n; j++) {
        real_t* __restrict__ c = C + j * ldc;
        if (be == 0.0) { for (int64_t i = 0; i < m; i++) c[i] = (real_t)0.0; }
        else if (be != 1.0) { for (int64_t i = 0; i < m; i++) c[i] *= rbe; }
        for (int64_t p = 0; p < k; p++) {
            const real_t t = ral * B[p + j * ldb]; const real_t* __restrict__ a = A + p * lda;
            #pragma omp simd
            for (int64_t i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}
static void gemm_tn_simd(int64_t m, int64_t n, int64_t k, double al, const real_t* __restrict__ A, int64_t lda, const real_t* __restrict__ B,
                         int64_t ldb, double be, real_t* __restrict__ C, int64_t ldc) {
    real_t ral = (real_t)al, rbe = (real_t)be;
    for (int64_t j = 0; j < n; j++) {
        const real_t* __restrict__ b = B + j * ldb; real_t* __restrict__ c = C + j * ldc;
        for (int64_t i = 0; i < m; i++) {
            const real_t* __restrict__ a = A + i * lda; real_t s = (real_t)0.0;
            #pragma omp simd reduction(+:s)
            for (int64_t p = 0; p < k; p++) s += a[p] * b[p];
            c[i] = be == 0.0 ? ral * s : ral * s + rbe * c[i];
        }
    }
}
static void gemm_tn_block4(int64_t m, int64_t n, int64_t k, double al, const real_t* __restrict__ A, int64_t lda, const real_t* __restrict__ B,
                           int64_t ldb, double be, real_t* __restrict__ C, int64_t ldc) {
    real_t ral = (real_t)al, rbe = (real_t)be;
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const real_t *b0 = B + j * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
        real_t *c0 = C + j * ldc, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
        for (int64_t i = 0; i < m; i++) {
            const real_t* a = A + i * lda; real_t s0 = (real_t)0.0, s1 = (real_t)0.0, s2 = (real_t)0.0, s3 = (real_t)0.0;
            for (int64_t p = 0; p < k; p++) { real_t ap = a[p]; s0 += ap * b0[p]; s1 += ap * b1[p]; s2 += ap * b2[p]; s3 += ap * b3[p]; }
            if (be == 0.0) { c0[i] = ral * s0; c1[i] = ral * s1; c2[i] = ral * s2; c3[i] = ral * s3; }
            else { c0[i] = ral * s0 + rbe * c0[i]; c1[i] = ral * s1 + rbe * c1[i]; c2[i] = ral * s2 + rbe * c2[i]; c3[i] = ral * s3 + rbe * c3[i]; }
        }
    }
    for (; j < n; j++) {
        const real_t* b = B + j * ldb; real_t* c = C + j * ldc;
        for (int64_t i = 0; i < m; i++) {
            const real_t* a = A + i * lda; real_t s = (real_t)0.0;
            for (int64_t p = 0; p < k; p++) s += a[p] * b[p];
            c[i] = be == 0.0 ? ral * s : ral * s + rbe * c[i];
        }
    }
}
static void small_gemm(int variant, int ta, int tb, int64_t m, int64_t n, int64_t k, double al, const real_t* A, int64_t lda,
                       const real_t* B, int64_t ldb, double be, real_t* C, int64_t ldc) {
    if (variant == 0 || (ta && tb) || (!ta && tb)) { gemm_plain(ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    if (!ta) { gemm_nn_axpy(m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    if (variant == 1) gemm_tn_simd(m, n, k, al, A, lda, B, ldb, be, C, ldc);
    else gemm_tn_block4(m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
typedef void (*kfun_t)(int64_t, int64_t, int64_t, double, const real_t*, int64_t, const real_t*, int64_t, double, real_t*, int64_t,
                       int64_t, int64_t, int64_t);   /* ..., ng, gs, pad: ng groups of n columns, group g starts at column g gs */
/*KERNELS*/
static void k_none(int64_t m, int64_t n, int64_t k, double al, const real_t* A, int64_t lda, const real_t* B, int64_t ldb,
                   double be, real_t* C, int64_t ldc, int64_t ng, int64_t gs, int64_t pad) { (void)m; (void)n; (void)k; (void)al; (void)A; (void)lda; (void)B; (void)ldb; (void)be; (void)C; (void)ldc; (void)ng; (void)gs; (void)pad; }
static const kfun_t KT_DEFAULT[] = {k_none};
static const int KF_DEFAULT[] = {0};
#ifndef KT
#define KT KT_DEFAULT
#define KF KF_DEFAULT
#endif
/*END KERNELS*/
/* call kernel id of the table (tests) */
void kcall(int id, int64_t m, int64_t n, int64_t k, double al, const real_t* A, int64_t lda, const real_t* B, int64_t ldb, double be,
           real_t* C, int64_t ldc, int64_t ng, int64_t gs) { KT[id](m, n, k, al, A, lda, B, ldb, be, C, ldc, ng, gs, 0); }
/* one grouped call: GEMMs with disjoint outputs, run concurrently; m n k <= small: inline kernel, else the BLAS gemm */
void gemms(int64_t n, const int8_t* ta, const int8_t* tb, const int64_t* m, const int64_t* nn, const int64_t* k,
           const int64_t* lda, const int64_t* ldb, const int64_t* ldc, const double* al, const double* be,
           const int64_t* A, const int64_t* B, const int64_t* C, const int32_t* kid, const int64_t* pad, void* fp, int lp64, int64_t small, int variant) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int64_t i = 0; i < n; i++) {
        if (kid[i] >= 0) { KT[kid[i]](m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i], (const real_t*)B[i], ldb[i], be[i],
                                      (real_t*)C[i], ldc[i], 1, 0, pad[i]); continue; }
        if (m[i] * nn[i] * k[i] <= small) {
            small_gemm(variant, ta[i], tb[i], m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i], (const real_t*)B[i], ldb[i], be[i],
                       (real_t*)C[i], ldc[i]);
            continue;
        }
        call_blas(fp, lp64, ta[i] ? 'T' : 'N', tb[i] ? 'T' : 'N', m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i],
                  (const real_t*)B[i], ldb[i], be[i], (real_t*)C[i], ldc[i]);
    }
}
/* stage 2 by output block: seg[s]..seg[s+1] are the GEMMs that write one output block; one thread runs them in order,
   so the block stays in cache between contributions and no colour barriers are needed */
void gemms_by_output(int64_t nseg, const int64_t* seg, const int8_t* ta, const int8_t* tb, const int64_t* m, const int64_t* nn,
                     const int64_t* k, const int64_t* lda, const int64_t* ldb, const int64_t* ldc, const double* al,
                     const double* be, const int64_t* A, const int64_t* B, const int64_t* C, const int32_t* kid, const int64_t* pad, void* fp, int lp64, int64_t small,
                     int variant) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t s = 0; s < nseg; s++)
        for (int64_t i = seg[s]; i < seg[s + 1]; i++) {
            if (kid[i] >= 0) { KT[kid[i]](m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i], (const real_t*)B[i], ldb[i], be[i],
                                          (real_t*)C[i], ldc[i], 1, 0, pad[i]); continue; }
            if (m[i] * nn[i] * k[i] <= small) {
                small_gemm(variant, ta[i], tb[i], m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i], (const real_t*)B[i],
                           ldb[i], be[i], (real_t*)C[i], ldc[i]);
                continue;
            }
            call_blas(fp, lp64, ta[i] ? 'T' : 'N', tb[i] ? 'T' : 'N', m[i], nn[i], k[i], al[i], (const real_t*)A[i], lda[i],
                      (const real_t*)B[i], ldb[i], be[i], (real_t*)C[i], ldc[i]);
        }
}
/* optional busy-time accounting of fused(): seconds per OpenMP thread spent inside tasks */
static double BUSY[1024]; static int BUSY_ON = 0;
void busy_reset(int on) { BUSY_ON = on; for (int i = 0; i < 1024; i++) BUSY[i] = 0.0; }
/* fused stage 2: runs whose GEMMs are all NN with a common m and run-time m (BLAS, inline loops or family-1 kernels,
   e.g. the b-first steps C += alpha T' A^T) go in row tiles of about tile_bytes instead of column tiles (1: on) */
static int ROWT2 = 0;
void set_rowt2(int on) { ROWT2 = on; }
double busy_get(int i) { return BUSY[i]; }
/* one GEMM through a kernel (kid >= 0), the inline loops or the BLAS gemm */
static inline void one_gemm(void* fp, int lp64, int64_t small, int variant, int kid, int64_t pad, int ta, int tb, int64_t m, int64_t n, int64_t k,
                            double al, const real_t* A, int64_t lda, const real_t* B, int64_t ldb, double be, real_t* C,
                            int64_t ldc) {
    if (m == 0 || n == 0) return;
    if (kid >= 0) { KT[kid](m, n, k, al, A, lda, B, ldb, be, C, ldc, 1, 0, pad); return; }
    if (m * n * k <= small) { small_gemm(variant, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    call_blas(fp, lp64, ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
/* fused step: task t runs its stage-1 GEMMs (producing T blocks) and then the stage-2 GEMMs that consume them, in
   order; tasks write disjoint outputs (dependency analysis at plan time), so one thread per task and T stays in cache */
void fused(int64_t ntask, const int64_t* o1, const int64_t* o2,
           const int8_t* ta1, const int8_t* tb1, const int64_t* m1, const int64_t* n1, const int64_t* k1, const int64_t* lda1,
           const int64_t* ldb1, const int64_t* ldc1, const double* al1, const double* be1, const int64_t* A1, const int64_t* B1,
           const int64_t* C1, const int32_t* kid1, const int64_t* pad1,
           const int8_t* ta2, const int8_t* tb2, const int64_t* m2, const int64_t* n2, const int64_t* k2, const int64_t* lda2,
           const int64_t* ldb2, const int64_t* ldc2, const double* al2, const double* be2, const int64_t* A2, const int64_t* B2,
           const int64_t* C2, const int32_t* kid2, const int64_t* pad2, void* fp, int lp64, int64_t small, int variant, int64_t tile_bytes,
           const int64_t* tmo, const int64_t* tmc, const int64_t* tw) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        double tb0 = BUSY_ON ? omp_get_wtime() : 0.0;
        if (tw[t] > 0) {
            int64_t mo = tmo[t], mc = tmc[t], w = tw[t];
            for (int64_t i0 = 0; i0 < mc; i0 += w) {
                int64_t wi = mc - i0 < w ? mc - i0 : w;
                for (int64_t i = o1[t]; i < o1[t + 1]; i++) {
                    int64_t mb = m1[i] / mc;
                    int kk = (kid1[i] >= 0 && KF[kid1[i]] == 1) ? kid1[i] : -1;
                    int64_t pp = kk >= 0 ? pad1[i] : 0;
                    one_gemm(fp, lp64, small, variant, kk, pp, ta1[i], tb1[i], wi * mb, n1[i], k1[i], al1[i], (const real_t*)A1[i] + i0 * mb,
                             lda1[i], (const real_t*)B1[i], ldb1[i], be1[i], (real_t*)C1[i] + i0 * mb, ldc1[i]);
                }
                for (int64_t r = o2[t]; r < o2[t + 1]; r++) {
                    const real_t* Bp = (const real_t*)B2[r] + i0 * ldb2[r]; real_t* Cp = (real_t*)C2[r] + i0 * ldc2[r];
                    if (kid2[r] >= 0 && KF[kid2[r]] == 2) {
                        KT[kid2[r]](m2[r], wi, k2[r], al2[r], (const real_t*)A2[r], lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r], mo, mc, pad2[r]);
                        continue;
                    }
                    for (int64_t g = 0; g < mo; g++)
                        one_gemm(fp, lp64, small, variant, -1, 0, ta2[r], tb2[r], m2[r], wi, k2[r], al2[r], (const real_t*)A2[r], lda2[r],
                                 Bp + g * mc * ldb2[r], ldb2[r], be2[r], Cp + g * mc * ldc2[r], ldc2[r]);
                }
            }
            if (BUSY_ON) BUSY[omp_get_thread_num() & 1023] += omp_get_wtime() - tb0;
            continue;
        }
        for (int64_t i = o1[t]; i < o1[t + 1]; i++) {
            if (kid1[i] >= 0) { KT[kid1[i]](m1[i], n1[i], k1[i], al1[i], (const real_t*)A1[i], lda1[i], (const real_t*)B1[i], ldb1[i],
                                            be1[i], (real_t*)C1[i], ldc1[i], 1, 0, pad1[i]); continue; }
            if (m1[i] * n1[i] * k1[i] <= small) { small_gemm(variant, ta1[i], tb1[i], m1[i], n1[i], k1[i], al1[i], (const real_t*)A1[i],
                                                             lda1[i], (const real_t*)B1[i], ldb1[i], be1[i], (real_t*)C1[i], ldc1[i]); continue; }
            call_blas(fp, lp64, ta1[i] ? 'T' : 'N', tb1[i] ? 'T' : 'N', m1[i], n1[i], k1[i], al1[i], (const real_t*)A1[i], lda1[i],
                      (const real_t*)B1[i], ldb1[i], be1[i], (real_t*)C1[i], ldc1[i]);
        }
        int64_t i = o2[t];
        while (i < o2[t + 1]) {
            int64_t e = i + 1;
            while (e < o2[t + 1] && C2[e] == C2[i] && n2[e] == n2[i] && ldc2[e] == ldc2[i]) e++;
            int64_t nc = n2[i], nt = tile_bytes > 0 ? tile_bytes / ((int64_t)sizeof(real_t) * (m2[i] > 0 ? m2[i] : 1)) : nc;
            if (ROWT2 && tile_bytes > 0 && e - i >= 2) {
                int rows = 1;
                for (int64_t r = i; r < e; r++)
                    if (ta2[r] || tb2[r] || m2[r] != m2[i] || (kid2[r] >= 0 && KF[kid2[r]] != 1)) { rows = 0; break; }
                int64_t mr = m2[i], mt = tile_bytes / ((int64_t)sizeof(real_t) * (nc > 0 ? nc : 1));
                mt = (mt / 16) * 16; if (mt < 16) mt = 16;
                if (rows && mr > nc && mt < mr) {
                    for (int64_t i0 = 0; i0 < mr; i0 += mt) {
                        int64_t w = mr - i0 < mt ? mr - i0 : mt;
                        for (int64_t r = i; r < e; r++)
                            one_gemm(fp, lp64, small, variant, kid2[r], pad2[r], 0, 0, w, nc, k2[r], al2[r], (const real_t*)A2[r] + i0, lda2[r],
                                     (const real_t*)B2[r], ldb2[r], be2[r], (real_t*)C2[r] + i0, ldc2[r]);
                    }
                    i = e; continue;
                }
            }
            if (nt < 8) nt = 8;
            for (int64_t r = i; r < e; r++) if (tb2[r] || (kid2[r] >= 0 && KF[kid2[r]] == 1)) nt = nc;
            if (e - i < 2 || nt >= nc) nt = nc;
            for (int64_t j0 = 0; j0 < nc; j0 += nt) {
                int64_t w = nc - j0 < nt ? nc - j0 : nt;
                for (int64_t r = i; r < e; r++) {
                    const real_t* Bp = (const real_t*)B2[r] + j0 * ldb2[r]; real_t* Cp = (real_t*)C2[r] + j0 * ldc2[r];
                    if (kid2[r] >= 0) { KT[kid2[r]](m2[r], w, k2[r], al2[r], (const real_t*)A2[r], lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r], 1, 0, pad2[r]);
                                        continue; }
                    if (m2[r] * w * k2[r] <= small) { small_gemm(variant, ta2[r], tb2[r], m2[r], w, k2[r], al2[r], (const real_t*)A2[r],
                                                                 lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r]); continue; }
                    call_blas(fp, lp64, ta2[r] ? 'T' : 'N', tb2[r] ? 'T' : 'N', m2[r], w, k2[r], al2[r], (const real_t*)A2[r], lda2[r],
                              Bp, ldb2[r], be2[r], Cp, ldc2[r]);
                }
            }
            i = e;
        }
        if (BUSY_ON) BUSY[omp_get_thread_num() & 1023] += omp_get_wtime() - tb0;
    }
}
/* fused step with multi-output stage 2 */
void fused_multi(int64_t ntask, const int64_t* o1, const int64_t* gt,
           const int8_t* ta1, const int8_t* tb1, const int64_t* m1, const int64_t* n1, const int64_t* k1, const int64_t* lda1,
           const int64_t* ldb1, const int64_t* ldc1, const double* al1, const double* be1, const int64_t* A1, const int64_t* B1,
           const int64_t* C1, const int32_t* kid1, const int64_t* pad1,
           const int8_t* ta2, const int8_t* tb2, const int64_t* m2, const int64_t* n2, const int64_t* k2, const int64_t* lda2,
           const int64_t* ldb2, const int64_t* ldc2, const double* al2, const double* be2, const int64_t* A2, const int64_t* B2,
           const int64_t* C2, const int32_t* kid2, const int64_t* pad2, void* fp, int lp64, int64_t small, int variant, int64_t tile_bytes,
           const int64_t* goff, const int64_t* gmem) {
    int64_t zcap = tile_bytes / (int64_t)sizeof(real_t) > 4096 ? tile_bytes / (int64_t)sizeof(real_t) : 4096;
    #pragma omp parallel
    {
        real_t* Z = (real_t*)malloc(sizeof(real_t) * zcap);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < ntask; t++) {
            for (int64_t i = o1[t]; i < o1[t + 1]; i++)
                one_gemm(fp, lp64, small, variant, kid1[i], pad1[i], ta1[i], tb1[i], m1[i], n1[i], k1[i], al1[i], (const real_t*)A1[i], lda1[i],
                         (const real_t*)B1[i], ldb1[i], be1[i], (real_t*)C1[i], ldc1[i]);
            for (int64_t g = gt[t]; g < gt[t + 1]; g++) {
                int64_t r0 = gmem[goff[g]], nm = goff[g + 1] - goff[g];
                if (nm == 1 || ta2[r0] || tb2[r0]) {
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q];
                        one_gemm(fp, lp64, small, variant, kid2[r], pad2[r], ta2[r], tb2[r], m2[r], n2[r], k2[r], al2[r], (const real_t*)A2[r],
                                 lda2[r], (const real_t*)B2[r], ldb2[r], be2[r], (real_t*)C2[r], ldc2[r]);
                    }
                    continue;
                }
                int64_t m = m2[r0], nc = n2[r0];
                int64_t w = zcap / (m > 0 ? m : 1); if (w < 1) w = 1; if (w > nc) w = nc;
                if (kid2[r0] >= 0 && KF[kid2[r0]] == 1) w = nc;
                if (m * w > zcap) {
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q];
                        one_gemm(fp, lp64, small, variant, kid2[r], pad2[r], ta2[r], tb2[r], m2[r], n2[r], k2[r], al2[r], (const real_t*)A2[r],
                                 lda2[r], (const real_t*)B2[r], ldb2[r], be2[r], (real_t*)C2[r], ldc2[r]);
                    }
                    continue;
                }
                for (int64_t j0 = 0; j0 < nc; j0 += w) {
                    int64_t wj = nc - j0 < w ? nc - j0 : w;
                    one_gemm(fp, lp64, small, variant, kid2[r0], pad2[r0], ta2[r0], tb2[r0], m, wj, k2[r0], 1.0, (const real_t*)A2[r0], lda2[r0],
                             (const real_t*)B2[r0] + j0 * ldb2[r0], ldb2[r0], 0.0, Z, m);
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q]; real_t a = (real_t)al2[r], b = (real_t)be2[r];
                        real_t* Cp = (real_t*)C2[r] + j0 * ldc2[r];
                        for (int64_t j = 0; j < wj; j++) {
                            real_t* __restrict__ c = Cp + j * ldc2[r]; const real_t* __restrict__ z = Z + j * m;
                            if (be2[r] == 0.0) { for (int64_t ii = 0; ii < m; ii++) c[ii] = a * z[ii]; }
                            else if (be2[r] == 1.0) { for (int64_t ii = 0; ii < m; ii++) c[ii] += a * z[ii]; }
                            else { for (int64_t ii = 0; ii < m; ii++) c[ii] = a * z[ii] + b * c[ii]; }
                        }
                    }
                }
            }
        }
        free(Z);
    }
}
/* canonical block (m0, m1, m2), C order <-> layout block with axes (p0, p1, p2); back: dst += src (into canonical) */
void relayout(const real_t* __restrict__ src, real_t* __restrict__ dst, const int64_t* __restrict__ boff, const int32_t* __restrict__ dims,
              const int32_t* __restrict__ cblk, const int64_t* __restrict__ cstart, int64_t nchunk, int p0, int p1, int p2, int back, int64_t chunk) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nchunk; c++) {
        int b = cblk[c]; int64_t o = boff[b], s0 = cstart[c];
        int64_t m[3] = {dims[3 * b], dims[3 * b + 1], dims[3 * b + 2]};
        int64_t n = m[0] * m[1] * m[2], e = s0 + chunk < n ? s0 + chunk : n;
        if (s0 >= e) continue;
        int64_t st[3]; st[p0] = m[p1] * m[p2]; st[p1] = m[p2]; st[p2] = 1;
        int64_t a0 = s0 / (m[1] * m[2]), rem = s0 - a0 * (m[1] * m[2]);
        int64_t a1 = rem / m[2], a2 = rem - a1 * m[2];
        int64_t i = s0, d0 = a0 * st[0] + a1 * st[1] + a2 * st[2], s2 = st[2];
        const real_t* sp0 = src + o; real_t* dp0 = dst + o;
        while (i < e) {
            int64_t len = m[2] - a2; if (i + len > e) len = e - i;
            if (back) {
                const real_t* __restrict__ sp = sp0 + d0; real_t* __restrict__ dp = dp0 + i;
                if (s2 == 1) { for (int64_t k = 0; k < len; k++) dp[k] += sp[k]; }
                else { for (int64_t k = 0; k < len; k++) dp[k] += sp[k * s2]; }
            } else {
                const real_t* __restrict__ sp = sp0 + i; real_t* __restrict__ dp = dp0 + d0;
                if (s2 == 1) { for (int64_t k = 0; k < len; k++) dp[k] = sp[k]; }
                else { for (int64_t k = 0; k < len; k++) dp[k * s2] = sp[k]; }
            }
            i += len; a2 += len; d0 += len * s2;
            if (a2 == m[2]) { a2 = 0; a1++; d0 = a0 * st[0] + a1 * st[1]; if (a1 == m[1]) { a1 = 0; a0++; d0 = a0 * st[0]; } }
        }
    }
}
/* y[rowmap ? rowmap[r] : r] = sum_j val[j] x[idx[j]] over the CSR rows r (point-group expansion and fold) */
void csr_mv(int64_t nrow, const int64_t* __restrict__ indptr, const int64_t* __restrict__ idx, const double* __restrict__ val,
            const real_t* __restrict__ x, real_t* __restrict__ y, const int64_t* __restrict__ rowmap) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < nrow; r++) {
        double s = 0.0;
        for (int64_t j = indptr[r]; j < indptr[r + 1]; j++) s += val[j] * (double)x[idx[j]];
        y[rowmap ? rowmap[r] : r] = (real_t)s;
    }
}
/* y += d[b] x on every block b (q = 0 terms as a diagonal) */
void diag_add(int64_t nb, const int64_t* __restrict__ boff, const int32_t* __restrict__ dims, const double* __restrict__ d,
              const real_t* __restrict__ x, real_t* __restrict__ y) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t b = 0; b < nb; b++) {
        int64_t o = boff[b], n = (int64_t)dims[3 * b] * dims[3 * b + 1] * dims[3 * b + 2]; real_t v = (real_t)d[b];
        const real_t* __restrict__ xp_ = x + o; real_t* __restrict__ yp_ = y + o;
        for (int64_t i = 0; i < n; i++) yp_[i] += v * xp_[i];
    }
}
int max_threads(void) { return omp_get_max_threads(); }
void set_threads(int n) { omp_set_num_threads(n); }
/* pair-coupled basis: in place over the siblings of every family task (f, p0, len): x_j = sum_i R[j, i] x_i (trans 0) or
   x_i = sum_j R[j, i] x_j (trans 1), n <= 16 siblings, positions in pieces of MIXC */
#define MIXC 512
void mix(int64_t ntask, const int64_t* __restrict__ tf, const int64_t* __restrict__ tp, const int64_t* __restrict__ tl,
         const int32_t* __restrict__ fn, const int64_t* __restrict__ fsib, const int64_t* __restrict__ fR,
         const int64_t* __restrict__ soff, const double* __restrict__ Rp, real_t* __restrict__ x, int trans) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t f = tf[t], p0 = tp[t], len = tl[t]; int n = fn[f];
        const double* R = Rp + fR[f]; const int64_t* so = soff + fsib[f];
        real_t v[16][MIXC], w[MIXC];
        for (int64_t q0 = 0; q0 < len; q0 += MIXC) {
            int64_t m = len - q0 < MIXC ? len - q0 : MIXC;
            for (int i = 0; i < n; i++) memcpy(v[i], x + so[i] + p0 + q0, sizeof(real_t) * m);
            for (int j = 0; j < n; j++) {
                for (int64_t p = 0; p < m; p++) w[p] = (real_t)0.0;
                for (int i = 0; i < n; i++) {
                    real_t r = (real_t)(trans ? R[i * n + j] : R[j * n + i]);
                    for (int64_t p = 0; p < m; p++) w[p] += r * v[i][p];
                }
                memcpy(x + so[j] + p0 + q0, w, sizeof(real_t) * m);
            }
        }
    }
}
void fill0(real_t* __restrict__ x, int64_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) x[i] = (real_t)0.0;
}
void fill0_ranges(real_t* __restrict__ x, const int64_t* __restrict__ seg, int64_t nseg) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t s = 0; s < nseg; s++) {
        int64_t lo = seg[2 * s], hi = seg[2 * s + 1];
        for (int64_t i = lo; i < hi; i++) x[i] = (real_t)0.0;
    }
}
double dot(const real_t* __restrict__ x, const real_t* __restrict__ y, int64_t n) {
    double s = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (int64_t i = 0; i < n; i++) s += (double)x[i] * (double)y[i];
    return s;
}
double axpy_nrm2(const real_t* __restrict__ v, real_t* __restrict__ u, double a, int64_t n) {
    double s = 0.0; real_t ra = (real_t)a;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (int64_t i = 0; i < n; i++) { real_t r = u[i] - ra * v[i]; u[i] = r; s += (double)r * (double)r; }
    return s;
}
void axpby(double a, const real_t* __restrict__ x, double b, real_t* __restrict__ y, int64_t n) {   /* y = a x + b y */
    real_t ra = (real_t)a, rb = (real_t)b;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) y[i] = ra * x[i] + rb * y[i];
}
void scal(double a, real_t* __restrict__ y, int64_t n) {
    real_t ra = (real_t)a;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) y[i] *= ra;
}
'''

_LIBS = {}
_BLAS = None


def _bind(lib):
    P, I64, D, C = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    lib.gemms.argtypes = [I64] + [P] * 15 + [P, C, I64, C]
    lib.gemms_by_output.argtypes = [I64, P] + [P] * 15 + [P, C, I64, C]
    lib.fused.argtypes = [I64, P, P] + [P] * 15 + [P] * 15 + [P, C, I64, C, I64, P, P, P]
    lib.fused_multi.argtypes = [I64, P, P] + [P] * 15 + [P] * 15 + [P, C, I64, C, I64, P, P]
    lib.relayout.argtypes = [P, P, P, P, P, P, I64, C, C, C, C, I64]
    lib.fill0.argtypes = [P, I64]
    lib.fill0_ranges.argtypes = [P, P, I64]
    lib.csr_mv.argtypes = [I64, P, P, P, P, P, P]
    lib.diag_add.argtypes = [I64, P, P, P, P, P]
    lib.dot.argtypes = [P, P, I64]; lib.dot.restype = D
    lib.axpy_nrm2.argtypes = [P, P, D, I64]; lib.axpy_nrm2.restype = D
    lib.axpby.argtypes = [D, P, D, P, I64]
    lib.scal.argtypes = [D, P, I64]
    lib.max_threads.restype = C
    lib.set_threads.argtypes = [C]
    lib.kcall.argtypes = [C, I64, I64, I64, D, P, I64, P, I64, D, P, I64, I64, I64]
    lib.busy_reset.argtypes = [C]
    lib.busy_get.argtypes = [C]; lib.busy_get.restype = D
    lib.set_rowt2.argtypes = [C]
    lib.mix.argtypes = [I64, P, P, P, P, P, P, P, P, P, C]
    return lib


def _lib(fp32=False):
    key = bool(fp32)
    if key not in _LIBS:
        src = ('#define SU2_FP32 1\n' + _SRC) if key else _SRC
        lib, _, _ = edc.compile_source(src, tag='su2cpu32' if key else 'su2cpu')
        _bind(lib)
        # OpenBLAS is called from every OpenMP thread at once; more threads than its build's MAX_THREADS can crash it.
        # Cap the OpenMP threads at that number.
        cap = _blas()[5]
        if cap > 0 and lib.max_threads() > cap:
            lib.set_threads(cap)
        _LIBS[key] = lib
    return _LIBS[key]


_KLIBS = {}


def _klib(gen, fp32=False):
    """The library with generated shape-specialised kernels gen, compiled once per (fp32, source)."""
    if not gen:
        return _lib(fp32)
    key = (bool(fp32), gen)
    if key not in _KLIBS:
        _lib(fp32)
        prefix = '#define SU2_FP32 1\n' if fp32 else ''
        src = prefix + _SRC.replace('/*KERNELS*/', gen)
        lib, _, _ = edc.compile_source(src, tag='su2cpuk32' if fp32 else 'su2cpuk')
        _KLIBS[key] = _bind(lib)
    return _KLIBS[key]


def _blas():
    """(fp_dgemm, fp_sgemm, library, path, nth, cap, lp64) of BLAS; its own threading set to one thread."""
    global _BLAS
    if _BLAS is None:
        env = os.environ.get('SU2CPU_BLAS')
        cands = [env] if env else sorted(glob.glob(os.path.join(os.path.dirname(np.__file__), '..', 'numpy.libs', '*openblas*.so*')))
        if cands:
            L = ctypes.CDLL(cands[0])
            lp64 = 0
            if hasattr(L, 'scipy_dgemm_64_') and hasattr(L, 'scipy_sgemm_64_'):
                fpd = ctypes.cast(L.scipy_dgemm_64_, ctypes.c_void_p).value
                fps = ctypes.cast(L.scipy_sgemm_64_, ctypes.c_void_p).value
            elif hasattr(L, 'dgemm_64_') and hasattr(L, 'sgemm_64_'):
                fpd = ctypes.cast(L.dgemm_64_, ctypes.c_void_p).value
                fps = ctypes.cast(L.sgemm_64_, ctypes.c_void_p).value
            elif hasattr(L, 'dgemm_') and hasattr(L, 'sgemm_'):
                fpd = ctypes.cast(L.dgemm_, ctypes.c_void_p).value
                fps = ctypes.cast(L.sgemm_, ctypes.c_void_p).value
                lp64 = 1
            else:
                raise RuntimeError('no dgemm/sgemm symbol found in ' + cands[0])
            for name in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads_64_', 'openblas_set_num_threads'):
                if hasattr(L, name):
                    getattr(L, name)(ctypes.c_int(1)); break
            nth = L.scipy_openblas_get_num_threads64_() if hasattr(L, 'scipy_openblas_get_num_threads64_') else -1
            cap = -1
            for name in ('scipy_openblas_get_config64_', 'scipy_openblas_get_config_64_', 'openblas_get_config64_', 'openblas_get_config'):
                if hasattr(L, name):
                    f = getattr(L, name); f.restype = ctypes.c_char_p
                    m_ = re.search(r'MAX_THREADS=(\d+)', (f() or b'').decode(errors='replace'))
                    cap = int(m_.group(1)) if m_ else -1
                    break
            _BLAS = (fpd, fps, L, cands[0], nth, cap, lp64)
        else:
            import scipy.linalg.cython_blas as cb
            api = ctypes.pythonapi
            api.PyCapsule_GetName.restype = ctypes.c_char_p; api.PyCapsule_GetName.argtypes = [ctypes.py_object]
            api.PyCapsule_GetPointer.restype = ctypes.c_void_p; api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            cd, cs = cb.__pyx_capi__['dgemm'], cb.__pyx_capi__['sgemm']
            fpd = api.PyCapsule_GetPointer(cd, api.PyCapsule_GetName(cd))
            fps = api.PyCapsule_GetPointer(cs, api.PyCapsule_GetName(cs))
            try:
                from threadpoolctl import threadpool_limits
                _BLAS_CTL = threadpool_limits(limits=1, user_api='blas')
            except Exception:
                _BLAS_CTL = None
            _BLAS = (fpd, fps, _BLAS_CTL, 'cython_blas', 1, -1, 1)
    return _BLAS


def _simd_info():
    """Return (arch, vbytes, has_32regs) for host SIMD vectorisation."""
    env = os.environ.get('SU2CPU_SIMD', '').lower()
    if env == 'avx512':
        return 'avx512', 64, True
    if env == 'avx2':
        return 'avx2', 32, False
    if env in ('neon', 'sse', 'generic'):
        return env, 16, env == 'neon'
    mach = platform.machine().lower()
    if mach in ('arm64', 'aarch64'):
        return 'neon', 16, True
    if os.path.exists('/proc/cpuinfo'):
        with open('/proc/cpuinfo') as f:
            txt = f.read()
        if 'avx512f' in txt:
            return 'avx512', 64, True
        if 'avx2' in txt:
            return 'avx2', 32, False
    return 'generic', 16, False


def _p(a):
    return a.ctypes.data


def _gen_kernels(classes, fp32=False):
    """C source of shape-specialised NN kernels (column-major, C = al A B + be C) and their table KT.
    Host-aware SIMD vector width (AVX-512 / AVX2 / NEON), pre-packed zero-copy fast path (pad > 0), and power-of-2 column tail ladder."""
    _, vbytes, reg32 = _simd_info()
    es = 4 if fp32 else 8
    rt = 'float' if fp32 else 'double'
    VLEN = vbytes // es
    out = [f'typedef {rt} vvec __attribute__((vector_size({vbytes})));',
           f'typedef {rt} vvecu __attribute__((vector_size({vbytes}), aligned({es}), may_alias));']
    names = []
    max_chunk = 8 if reg32 else 4
    jw_map32 = lambda v: 8 if v <= 3 else 6 if v == 4 else 4 if v <= 6 else 3 if v == 7 else 2
    jw_map16 = lambda v: 8 if v == 1 else 6 if v == 2 else 4 if v == 3 else 3
    for fam, a, b in classes:
        if fam == 2:
            M, K = a, b
            V = (M + VLEN - 1) // VLEN; R = M - VLEN * (V - 1)
            W = VLEN * V
            chunks = [(0, V)] if V <= max_chunk else [(q0, min(max_chunk, V - q0)) for q0 in range(0, V, max_chunk)]
            JW = (jw_map32 if reg32 else jw_map16)(max(v for _, v in chunks))
            ladder = [JW, 4, 1] if JW == 8 else ([JW, 1] if JW > 1 else [1])
            nm = f's2_{M}_{K}'; names.append(nm)
            L = [f'static void {nm}(int64_t m, int64_t n, int64_t k, double al, const {rt}* __restrict__ A, int64_t lda,',
                 f'        const {rt}* __restrict__ B, int64_t ldb, double be, {rt}* __restrict__ C, int64_t ldc, int64_t ng, int64_t gs, int64_t pad) {{',
                 '    (void)m; (void)k;',
                 f'    const {rt} ral = ({rt})al, rbe = ({rt})be;',
                 f'    {rt} ap_buf[{K * W}] __attribute__((aligned(64)));',
                 f'    const {rt}* ap = pad ? A : ap_buf;',
                 '    if (!pad) {',
                 f'        for (int p = 0; p < {K}; p++) {{ for (int i = 0; i < {M}; i++) ap_buf[p * {W} + i] = A[i + p * lda];'
                 f' for (int i = {M}; i < {W}; i++) ap_buf[p * {W} + i] = ({rt})0.0; }}',
                 '    }',
                 '    for (int64_t g = 0; g < ng; g++) {',
                 f'    const {rt}* Bg = B + g * gs * ldb; {rt}* Cg = C + g * gs * ldc;',
                 '    int64_t j = 0;']
            for idx_w, jwb in enumerate(ladder):
                hdr = f'    for (; j + {jwb} <= n; j += {jwb}) {{' if (idx_w == 0 or jwb == 1) else f'    if (j + {jwb} <= n) {{'
                L.append(hdr)
                L.append(f'        const {rt}* bc[{jwb}]; _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) bc[t] = Bg + (j + t) * ldb;')
                for (q0, v) in chunks:
                    L.append('        {')
                    L.append(f'            vvec acc[{v}][{jwb}];')
                    L.append(f'            _Pragma("GCC unroll 8") for (int q = 0; q < {v}; q++) _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) acc[q][t] = (vvec){{0}};')
                    L.append(f'            for (int p = 0; p < {K}; p++) {{')
                    L.append(f'                const {rt}* a = ap + p * {W} + {VLEN * q0};')
                    if v <= (6 if reg32 else 2):
                        L.append(f'                vvec av[{v}]; _Pragma("GCC unroll 8") for (int q = 0; q < {v}; q++) av[q] = *(const vvec*)(a + {VLEN} * q);')
                        L.append(f'                _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) {{ const {rt} x = bc[t][p]; '
                                 f'_Pragma("GCC unroll 8") for (int q = 0; q < {v}; q++) acc[q][t] += av[q] * x; }}')
                    else:
                        L.append(f'                _Pragma("GCC unroll 8") for (int q = 0; q < {v}; q++) {{ const vvec aq = *(const vvec*)(a + {VLEN} * q); '
                                 f'_Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) acc[q][t] += aq * bc[t][p]; }}')
                    L.append('            }')
                    full = v if (q0 + v < V or R == VLEN) else v - 1
                    L.append(f'            _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) {{')
                    if full:
                        L.append(f'                _Pragma("GCC unroll 8") for (int q = 0; q < {full}; q++) {{')
                        L.append(f'                    vvecu* cq = (vvecu*)(Cg + (j + t) * ldc + {VLEN * q0} + {VLEN} * q);')
                        L.append('                    if (be == 0.0) *cq = acc[q][t] * ral; else if (be == 1.0) *cq += acc[q][t] * ral; else *cq = acc[q][t] * ral + *cq * rbe;')
                        L.append('                }')
                    if full < v:
                        L.append(f'                {rt}* cr = Cg + (j + t) * ldc + {VLEN * (V - 1)};')
                        L.append(f'                _Pragma("GCC unroll 8") for (int r = 0; r < {R}; r++) cr[r] = be == 0.0 ? acc[{v - 1}][t][r] * ral : acc[{v - 1}][t][r] * ral + rbe * cr[r];')
                    L.append('            }')
                    L.append('        }')
                if idx_w > 0 and jwb > 1:
                    L.append(f'        j += {jwb};')
                L.append('    }')
            L.append('    }')
            L.append('}')
        else:
            N, K = a, b
            max_w = 12 if reg32 else 6
            nch = (N + max_w - 1) // max_w; w0 = (N + nch - 1) // nch
            cols = [(c0, min(w0, N - c0)) for c0 in range(0, N, w0)]
            nm = f's1_{N}_{K}'; names.append(nm)
            L = [f'static void {nm}(int64_t m, int64_t n, int64_t k, double al, const {rt}* __restrict__ A, int64_t lda,',
                 f'        const {rt}* __restrict__ B, int64_t ldb, double be, {rt}* __restrict__ C, int64_t ldc, int64_t ng, int64_t gs, int64_t pad) {{',
                 '    (void)n; (void)k; (void)ng; (void)gs;',
                 f'    const {rt} ral = ({rt})al, rbe = ({rt})be;',
                 f'    {rt} bp_buf[{K * N}];',
                 '    const void* _unused_bp_ref = B; (void)_unused_bp_ref;',
                 f'    const {rt}* bp = pad ? B : bp_buf;',
                 '    if (!pad) {',
                 f'        for (int p = 0; p < {K}; p++) for (int j = 0; j < {N}; j++) bp_buf[p * {N} + j] = B[p + j * ldb];',
                 '    }',
                 '    int64_t i = 0;']
            for RV in (2, 1):
                L.append(f'    for (; i + {VLEN * RV} <= m; i += {VLEN * RV}) {{')
                for (c0, w) in cols:
                    L.append('        {')
                    L.append(f'            vvec acc[{RV}][{w}];')
                    L.append(f'            _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) acc[q][t] = (vvec){{0}};')
                    L.append(f'            for (int p = 0; p < {K}; p++) {{')
                    L.append(f'                vvec av[{RV}]; _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) av[q] = *(const vvecu*)(A + i + {VLEN} * q + p * lda);')
                    L.append(f'                _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) {{ const {rt} x = bp[p * {N} + {c0} + t]; '
                             f'_Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) acc[q][t] += av[q] * x; }}')
                    L.append('            }')
                    L.append(f'            _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) {{')
                    L.append(f'                vvecu* cj = (vvecu*)(C + i + {VLEN} * q + ({c0} + t) * ldc);')
                    L.append('                if (be == 0.0) *cj = acc[q][t] * ral; else if (be == 1.0) *cj += acc[q][t] * ral; else *cj = acc[q][t] * ral + *cj * rbe;')
                    L.append('            }')
                    L.append('        }')
                L.append('    }')
            L += ['    for (; i < m; i++)',
                  f'        for (int j = 0; j < {N}; j++) {{',
                  f'            {rt} s = ({rt})0.0;',
                  f'            for (int p = 0; p < {K}; p++) s += A[i + p * lda] * bp[p * {N} + j];',
                  f'            C[i + j * ldc] = be == 0.0 ? s * ral : s * ral + rbe * C[i + j * ldc];',
                  '        }',
                  '}']
        out += L
    out.append('static const kfun_t KT_GEN[] = {' + ', '.join(names) + '};')
    out.append('static const int KF_GEN[] = {' + ', '.join(str(c[0]) for c in classes) + '};')
    out.append('#define KT KT_GEN')
    out.append('#define KF KF_GEN')
    return '\n'.join(out) + '\n'


class SU2CPU(G.SU2GPU):
    xp = np

    def __init__(self, *args, **kwargs):
        # Load the C library and set OpenBLAS to one thread before the host builds its multiplet bases.
        fp32 = bool(kwargs.pop('fp32', os.environ.get('SU2CPU_FP32', '0') != '0'))
        self.fp32 = fp32
        _lib(fp32=self.fp32)
        super().__init__(*args, fp32=self.fp32, **kwargs)
        for buf in (getattr(self, 'xl', None), getattr(self, 'yl', None), getattr(self, 'T', None)):
            if buf is not None:
                edc.advise_hugepage(buf)

    transpose_a = True                   # stage 2 as NN GEMMs on pre-transposed reduced matrices (contiguous, vectorisable); 36d S=0 fused 0.94 -> 0.77 s (job 4815372)

    def _transposed_tables(self):
        """Copies A^T of every reduced matrix (row-major), and sorted base pointers to map an address into A to A^T."""
        if getattr(self, '_AT', None) is None:
            arrs = {}                                     # distinct reduced matrices of all parts (shared ones once)
            for Ad in self.Adev:
                for v in Ad.values():
                    arrs.setdefault(_p(v), v)
            keys = list(arrs)
            self._AT = {kk: np.ascontiguousarray(arrs[kk].T) for kk in keys}
            base = np.array(keys, np.int64); o = np.argsort(base)
            self._ATkeys = [keys[i] for i in o]; self._ATbase = base[o]
            self._ATend = np.array([kk + arrs[kk].nbytes for kk in self._ATkeys], np.int64)
            self._ATrows = np.array([arrs[kk].shape[0] for kk in self._ATkeys], np.int64)
            self._ATcols = np.array([arrs[kk].shape[1] for kk in self._ATkeys], np.int64)
            self._ATptr = np.array([_p(self._AT[kk]) for kk in self._ATkeys], np.int64)
            tbase = self._ATptr.copy(); to = np.argsort(tbase)
            self._ATtbase = tbase[to]
            self._ATtend = np.array([tbase[i] + self._AT[self._ATkeys[i]].nbytes for i in to], np.int64)
            self._Adevbase = self._ATbase
            self._Adevend = self._ATend
        return self

    def _to_nn(self, c):
        """ta=1 GEMMs whose A points into a reduced matrix (row-major, ld = its columns): rewrite as ta=0 on A^T."""
        sel = np.flatnonzero(c['ta'] == 1)
        if not len(sel):
            return c
        self._transposed_tables()
        A = c['A'][sel]
        j = np.searchsorted(self._ATbase, A, side='right') - 1
        inside = (j >= 0) & (A < self._ATend[np.clip(j, 0, None)])
        sel, A, j = sel[inside], A[inside], j[inside]
        off = (A - self._ATbase[j]) // self.es
        row, col = off // self._ATcols[j], off % self._ATcols[j]
        assert np.all(c['lda'][sel] == self._ATcols[j]), 'unexpected leading dimension'
        c['A'][sel] = self._ATptr[j] + (col * self._ATrows[j] + row) * self.es
        c['lda'][sel] = self._ATrows[j]
        c['ta'][sel] = 0
        return c

    def _prepare(self, groups):
        cnt = [len(g['A']) for g in groups]
        rep = lambda key, dt: np.repeat(np.array([g[key] for g in groups], dt), cnt)
        cat = lambda key: np.concatenate([np.asarray(g[key], np.int64) for g in groups]) if groups else np.zeros(0, np.int64)
        c = dict(n=int(sum(cnt)), ta=rep('ta', np.int8), tb=rep('tb', np.int8), m=rep('m', np.int64), nn=rep('n', np.int64),
                 k=rep('k', np.int64), lda=rep('lda', np.int64), ldb=rep('ldb', np.int64), ldc=rep('ldc', np.int64),
                 al=rep('alpha', np.float64), be=rep('beta', np.float64), A=cat('A'), B=cat('B'), C=cat('C'), count=int(sum(cnt)))
        c['kid'] = np.full(c['n'], -1, np.int32)          # shape-specialised kernel of each GEMM (-1: inline loops or BLAS)
        c['pad'] = np.zeros(c['n'], np.int64)
        return self._post(c)

    def _prepare_packed(self, s2, Tp, es):
        """Flat per-GEMM arrays of one stage-2 colour from its packed record (no per-group objects)."""
        K, sz = s2['keys'], s2['sizes']; N = int(sz.sum())
        rep = lambda col, dt: np.repeat(K[:, col].astype(dt), sz)
        m_, k_ = rep(0, np.int64), rep(2, np.int64)
        c = dict(n=N, ta=np.ones(N, np.int8), tb=np.zeros(N, np.int8), m=m_, nn=rep(1, np.int64), k=k_, lda=rep(3, np.int64),
                 ldb=k_.copy(), ldc=m_.copy(), al=rep(4, np.float64), be=np.ones(N), A=np.asarray(s2['A'], np.int64),
                 B=np.asarray(s2['B'], np.int64) * es + Tp, C=np.asarray(s2['C'], np.int64), count=N)
        c['kid'] = np.full(N, -1, np.int32)
        c['pad'] = np.zeros(N, np.int64)
        return self._post(c)

    def _post(self, c):
        if self.transpose_a and c['n']:
            c = self._to_nn(c)
        if self.sort_gemms and c['n']:
            o = np.argsort(-(c['m'] * c['nn'] * c['k']), kind='stable')
            for key in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid', 'pad'):
                c[key] = np.ascontiguousarray(c[key][o])
        return c

    small = 262144                       # GEMMs with m n k <= small use the inline kernel instead of the BLAS call
    variant = 2                          # inline kernel variant (see the C source); 2 measured fastest (job 4814570)
    sort_gemms = False                   # order the GEMMs of each call by decreasing m n k (set before the plan is built)

    by_output = False                    # stage 2 of each step as one call grouped by output block (else colour by colour)

    def _merge_stage2(self):
        """Per step, all stage-2 colours as one list sorted by output pointer, with segment starts (output-centric run)."""
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid', 'pad')
        self.exe2 = []
        for pair, c1, c2 in self.exe:
            if not c2:
                self.exe2.append((pair, c1, None)); continue
            cat = {k_: np.concatenate([c[k_] for c in c2]) for k_ in keys}
            o = np.argsort(cat['C'], kind='stable')          # stable: contributions to one block keep their colour order
            cat = {k_: np.ascontiguousarray(v[o]) for k_, v in cat.items()}
            Cs = cat['C']
            starts = np.flatnonzero(np.r_[True, Cs[1:] != Cs[:-1]])
            cat['seg'] = np.r_[starts, len(Cs)].astype(np.int64); cat['nseg'] = len(starts); cat['n'] = len(Cs)
            self.exe2.append((pair, c1, cat))

    fused_steps = True                   # each step as tasks of (stage-1 GEMMs, the stage-2 GEMMs that use their T), see _fuse; 36d S=0 1.29 -> 0.94 s, S=1 4.93 -> 3.63 s

    def _fuse(self):
        """Per step: tasks = connected components of 'T block -> output block' (a stage-2 GEMM reads one T block and writes
        one output block); each task holds the stage-1 GEMMs that write its T blocks and its stage-2 GEMMs (sorted by
        output).  Different tasks write disjoint outputs and disjoint T blocks.  Tasks sorted by flops, largest first."""
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid', 'pad')
        self.exe3 = []; self.fuse_stats = []
        for pair, c1, c2 in self.exe:
            if not c2:
                self.exe3.append((pair, c1, None)); continue
            s2 = {k_: np.concatenate([c[k_] for c in c2]) for k_ in keys}
            r0 = c1['C']; r1 = r0 + c1['m'] * c1['nn'] * self.es         # T region of every stage-1 GEMM (ldc = m)
            o = np.argsort(r0); rs, re_ = r0[o], r1[o]
            def inside(ptr):
                j_ = np.searchsorted(rs, ptr, side='right') - 1
                ok = (j_ >= 0) & (ptr < re_[np.clip(j_, 0, None)])
                return ok, j_
            okB, jB = inside(s2['B']); okA, jA = inside(s2['A'])          # b-first steps read T as operand A
            assert np.all(okB | okA), 'a stage-2 GEMM reads outside every T block'
            reg = o[np.where(okB, jB, jA)]                        # stage-1 GEMM (T block) read by each stage-2 GEMM
            outs, out_id = np.unique(s2['C'], return_inverse=True)
            n1, no = len(r0), len(outs)
            # connected components of the bipartite graph (T block, output block), vectorised (scipy)
            g = _sp.coo_matrix((np.ones(len(reg), np.int8), (reg, n1 + out_id)), shape=(n1 + no, n1 + no))
            root = _cc(g, directed=False)[1]
            comp1 = root[:n1]; comp2 = root[n1 + out_id]
            labs, cid = np.unique(np.concatenate([comp1, comp2]), return_inverse=True)
            c1id, c2id = cid[:n1], cid[n1:]
            fl1 = np.bincount(c1id, weights=2.0 * c1['m'] * c1['nn'] * c1['k'], minlength=len(labs))
            fl2 = np.bincount(c2id, weights=2.0 * s2['m'] * s2['nn'] * s2['k'], minlength=len(labs))
            rank = np.empty(len(labs), np.int64); rank[np.argsort(-(fl1 + fl2), kind='stable')] = np.arange(len(labs))
            p1 = np.argsort(rank[c1id], kind='stable')
            p2 = np.lexsort((s2['C'], rank[c2id]))
            t1 = {k_: np.ascontiguousarray(c1[k_][p1]) for k_ in keys}
            t2 = {k_: np.ascontiguousarray(s2[k_][p2]) for k_ in keys}
            t1['off'] = np.r_[0, np.cumsum(np.bincount(rank[c1id], minlength=len(labs)))].astype(np.int64)
            t2['off'] = np.r_[0, np.cumsum(np.bincount(rank[c2id], minlength=len(labs)))].astype(np.int64)
            t1['ntask'] = len(labs)
            self._row_tile_info(t1, t2)
            if self.multi_out:
                self._multi_groups(t2)
            self.exe3.append((pair, t1, t2))
            tb = np.bincount(rank[c1id], weights=float(self.es) * c1['m'] * c1['nn'], minlength=len(labs))
            self.fuse_stats.append((len(labs), float(tb.max()), float(np.median(tb))))
        self._mark_first_writes()

    def _mark_first_writes(self):
        """Set beta = 0 on the first full-block write to each output block per pair, and record unwritten yl element intervals."""
        self._yl_zero_seg = {}
        if self.multi_out or getattr(self, 'yl', None) is None:
            return
        yl_ptrs = _p(self.yl) + self.boff.astype(np.int64) * self.es
        so = np.argsort(yl_ptrs)
        yl_s = yl_ptrs[so]
        bo_s = so.astype(np.int64)
        blk_len = np.prod(self.bdims, axis=1).astype(np.int64)
        covered_by_pair = {}
        for pair, _, t2 in self.exe3:
            if t2 is None or not len(t2['C']):
                covered_by_pair.setdefault(pair, np.zeros(len(self.boff), bool))
                continue
            cov = covered_by_pair.setdefault(pair, np.zeros(len(self.boff), bool))
            uC, first_idx = np.unique(t2['C'], return_index=True)
            pos = np.searchsorted(yl_s, uC)
            valid = (pos < len(yl_s)) & (yl_s[np.clip(pos, 0, max(len(yl_s) - 1, 0))] == uC)
            if not valid.any():
                continue
            idx_v = first_idx[valid]
            bo_v = bo_s[pos[valid]]
            can_zero = (~cov[bo_v]) & (t2['m'][idx_v] * t2['nn'][idx_v] == blk_len[bo_v]) & (t2['ldc'][idx_v] == t2['m'][idx_v])
            if can_zero.any():
                t2['be'][idx_v[can_zero]] = 0.0
                cov[bo_v[can_zero]] = True
        for pair, cov in covered_by_pair.items():
            uncov = np.flatnonzero(~cov)
            if not len(uncov):
                self._yl_zero_seg[pair] = np.zeros((0, 2), np.int64)
                continue
            st = self.boff[uncov].astype(np.int64)
            en = st + blk_len[uncov]
            o = np.argsort(st)
            st, en = st[o], en[o]
            keep = en > st
            st, en = st[keep], en[keep]
            if not len(st):
                self._yl_zero_seg[pair] = np.zeros((0, 2), np.int64)
                continue
            segs = [[int(st[0]), int(en[0])]]
            for s, e in zip(st[1:].tolist(), en[1:].tolist()):
                if s <= segs[-1][1]:
                    if e > segs[-1][1]:
                        segs[-1][1] = e
                else:
                    segs.append([s, e])
            self._yl_zero_seg[pair] = np.ascontiguousarray(segs, np.int64)

    specialize = True                    # generate shape-specialised kernels for the plan's most frequent small dimensions
    spec_cover = 0.97                    # ... until they cover this share of the specialisable flops
    spec_max = 240                       # ... at most this many kernels
    spec_mk = 80                         # family 2: m, k constant and <= this (n at run time); 42b: m, k ~ 44-74
    spec_nk = 80                         # family 1: n <= this and k <= spec_mk constant (m at run time)

    def _L(self):
        return _klib(getattr(self, '_kgen', ''), fp32=self.fp32)

    def _specialize(self):
        """Pick the (m, k) and (n, k) classes with most flops among the plan's NN GEMMs, generate specialised SIMD kernels
        and pre-pack immutable reduced-matrix operands once."""
        cs = [c1 for _, c1, _ in self.exe] + [c for _, _, c2 in self.exe for c in c2]
        cs = [c for c in cs if c['n']]
        if not cs:
            self._kgen = ''; self.spec_stats = {}; return
        m, n, k = (np.concatenate([c[x] for c in cs]) for x in ('m', 'nn', 'k'))
        nn_ = np.concatenate([(c['ta'] == 0) & (c['tb'] == 0) for c in cs])
        fl = 2.0 * m * n * k
        f2 = nn_ & (m <= self.spec_mk) & (k <= self.spec_mk)
        f1 = nn_ & ~f2 & (n <= self.spec_nk) & (k <= self.spec_mk)
        cand = {}
        for fam, sel, d1 in ((2, f2, m), (1, f1, n)):
            if sel.any():
                key = d1[sel] * 4096 + k[sel]
                u, inv = np.unique(key, return_inverse=True)
                w = np.bincount(inv, weights=fl[sel])
                for kk, ww in zip(u, w):
                    cand[(fam, int(kk) // 4096, int(kk) % 4096)] = float(ww)
        order = sorted(cand, key=lambda c_: -cand[c_])
        tot = sum(cand.values()); chosen, acc = [], 0.0
        for c_ in order:
            if len(chosen) >= self.spec_max or acc >= self.spec_cover * tot:
                break
            chosen.append(c_); acc += cand[c_]
        self._transposed_tables()
        _, vbytes, _ = _simd_info()
        VLEN = vbytes // self.es
        f2_pairs = sorted((m_ * 4096 + k_, i) for i, (fam, m_, k_) in enumerate(chosen) if fam == 2)
        f1_pairs = sorted((n_ * 4096 + k_, i) for i, (fam, n_, k_) in enumerate(chosen) if fam == 1)
        f2_k = np.array([x[0] for x in f2_pairs], np.int64)
        f2_i = np.array([x[1] for x in f2_pairs], np.int32)
        f1_k = np.array([x[0] for x in f1_pairs], np.int64)
        f1_i = np.array([x[1] for x in f1_pairs], np.int32)
        # Collect unique immutable reduced-matrix slices for pre-packing
        pack_items = {}
        pack_arrays = []
        pack_total_bytes = 0
        def _inside(ptr, bases, ends):
            j_ = np.searchsorted(bases, ptr, side='right') - 1
            return (j_ >= 0) & (ptr < ends[np.clip(j_, 0, max(len(ends) - 1, 0))])
        for c in cs:
            sel_nn = (c['ta'] == 0) & (c['tb'] == 0)
            is2 = sel_nn & (c['m'] <= self.spec_mk) & (c['k'] <= self.spec_mk)
            is1 = sel_nn & ~is2 & (c['nn'] <= self.spec_nk) & (c['k'] <= self.spec_mk)
            kid = np.full(c['n'], -1, np.int32)
            if len(f2_k) and is2.any():
                idx2 = np.flatnonzero(is2)
                key2 = c['m'][idx2] * 4096 + c['k'][idx2]
                pos2 = np.searchsorted(f2_k, key2)
                ok2 = (pos2 < len(f2_k)) & (f2_k[np.clip(pos2, 0, len(f2_k) - 1)] == key2)
                kid[idx2[ok2]] = f2_i[pos2[ok2]]
            if len(f1_k) and is1.any():
                idx1 = np.flatnonzero(is1)
                key1 = c['nn'][idx1] * 4096 + c['k'][idx1]
                pos1 = np.searchsorted(f1_k, key1)
                ok1 = (pos1 < len(f1_k)) & (f1_k[np.clip(pos1, 0, len(f1_k) - 1)] == key1)
                kid[idx1[ok1]] = f1_i[pos1[ok1]]
            c['kid'] = kid
            c['pad'] = np.zeros(c['n'], np.int64)
            # Identify pre-packable operands inside reduced matrices (_AT for f2 A, Adev for f1 B)
            h2 = np.flatnonzero((kid >= 0) & is2 & (c['m'] > 0) & (c['k'] > 0) & (c['lda'] >= c['m']))
            if len(h2):
                inA = _inside(c['A'][h2], self._ATtbase, self._ATtend)
                for ii in h2[inA]:
                    M_, K_, ld_, ptr_ = int(c['m'][ii]), int(c['k'][ii]), int(c['lda'][ii]), int(c['A'][ii])
                    W_ = ((M_ + VLEN - 1) // VLEN) * VLEN
                    pk = (2, ptr_, M_, K_, ld_)
                    if pk not in pack_items:
                        raw = (ctypes.c_char * ((K_ * ld_ - (ld_ - M_)) * self.es)).from_address(ptr_)
                        arr_raw = np.frombuffer(raw, dtype=self.vdtype)
                        buf = np.zeros((K_, W_), dtype=self.vdtype)
                        for p_ in range(K_):
                            buf[p_, :M_] = arr_raw[p_ * ld_:p_ * ld_ + M_]
                        off_b = (pack_total_bytes + 63) & ~63
                        pack_items[pk] = (off_b, W_)
                        pack_arrays.append((off_b, buf.ravel()))
                        pack_total_bytes = off_b + buf.nbytes
            h1 = np.flatnonzero((kid >= 0) & is1 & (c['nn'] > 0) & (c['k'] > 0) & (c['ldb'] >= c['k']))
            if len(h1):
                inB = _inside(c['B'][h1], self._Adevbase, self._Adevend)
                for ii in h1[inB]:
                    N_, K_, ld_, ptr_ = int(c['nn'][ii]), int(c['k'][ii]), int(c['ldb'][ii]), int(c['B'][ii])
                    pk = (1, ptr_, N_, K_, ld_)
                    if pk not in pack_items:
                        raw = (ctypes.c_char * ((N_ * ld_ - (ld_ - K_)) * self.es)).from_address(ptr_)
                        arr_raw = np.frombuffer(raw, dtype=self.vdtype)
                        buf = np.empty((K_, N_), dtype=self.vdtype)
                        for j_ in range(N_):
                            buf[:, j_] = arr_raw[j_ * ld_:j_ * ld_ + K_]
                        off_b = (pack_total_bytes + 63) & ~63
                        pack_items[pk] = (off_b, N_)
                        pack_arrays.append((off_b, buf.ravel()))
                        pack_total_bytes = off_b + buf.nbytes
        if pack_total_bytes:
            arena = np.empty(pack_total_bytes + 64, dtype=np.uint8)
            base_off = (-arena.ctypes.data) & 63
            self._pack_arena = arena
            arena_base = arena.ctypes.data + base_off
            for off_b, flat in pack_arrays:
                bflat = flat.view(np.uint8)
                arena[base_off + off_b:base_off + off_b + len(bflat)] = bflat
            edc.advise_hugepage(arena)
            for c in cs:
                kid = c['kid']
                sel_nn = (c['ta'] == 0) & (c['tb'] == 0)
                is2 = sel_nn & (c['m'] <= self.spec_mk) & (c['k'] <= self.spec_mk)
                is1 = sel_nn & ~is2 & (c['nn'] <= self.spec_nk) & (c['k'] <= self.spec_mk)
                for ii in np.flatnonzero((kid >= 0) & is2):
                    pk = (2, int(c['A'][ii]), int(c['m'][ii]), int(c['k'][ii]), int(c['lda'][ii]))
                    if pk in pack_items:
                        off_b, W_ = pack_items[pk]
                        c['A'][ii] = arena_base + off_b
                        c['pad'][ii] = W_
                for ii in np.flatnonzero((kid >= 0) & is1):
                    pk = (1, int(c['B'][ii]), int(c['nn'][ii]), int(c['k'][ii]), int(c['ldb'][ii]))
                    if pk in pack_items:
                        off_b, W_ = pack_items[pk]
                        c['B'][ii] = arena_base + off_b
                        c['pad'][ii] = W_
        self._kgen = _gen_kernels(chosen, fp32=self.fp32) if chosen else ''
        self.spec_stats = dict(kernels=len(chosen), flop_share=float(acc / fl.sum()), specialisable_share=float(tot / fl.sum()))

    tile_bytes = 262144                  # fused stage 2: output tiles of about this size take all their contributions in turn (0: off)

    rows_bytes = 0                       # fused tasks: stage-1 rows and the stage-2 columns they feed in tiles of about this size (0: off)

    def _row_tile_info(self, t1, t2):
        """Per task: whether row tiles apply (all GEMMs NN; every T block mo columns, rows mc mb_tau with ld = rows; every
        stage-2 GEMM n = mo mc, k = ldb = mb), mo, mc and the bytes per row group ic (T rows, X rows, output columns)."""
        nt = t1['ntask']; o1, o2 = t1['off'], t2['off']
        c1n, c2n = np.diff(o1), np.diff(o2)
        ok = (c1n > 0) & (c2n > 0)
        mo = np.zeros(nt, np.int64); mc = np.zeros(nt, np.int64); per = np.zeros(nt)
        if ok.any():
            s1, s2 = o1[:-1][ok], o2[:-1][ok]
            n1min = np.minimum.reduceat(t1['nn'], s1); n1max = np.maximum.reduceat(t1['nn'], s1)
            n2min = np.minimum.reduceat(t2['nn'], s2); n2max = np.maximum.reduceat(t2['nn'], s2)
            good = (n1min == n1max) & (n2min == n2max) & (n1min > 0) & (n2min % np.maximum(n1min, 1) == 0)
            mo_ = n1min; mc_ = np.where(good, n2min // np.maximum(n1min, 1), 0)
            mo[ok] = mo_; mc[ok] = mc_
            mc1 = np.repeat(mc, c1n); mc2 = np.repeat(mc, c2n)
            g1 = ((t1['ta'] == 0) & (t1['tb'] == 0) & (t1['ldc'] == t1['m']) & (t1['lda'] == t1['m'])
                  & (mc1 > 0) & (t1['m'] % np.maximum(mc1, 1) == 0)
                  & ((t1['pad'] == 0) | ~((t1['m'] <= self.spec_mk) & (t1['k'] <= self.spec_mk))))
            g2 = ((t2['ta'] == 0) & (t2['tb'] == 0) & (t2['ldb'] == t2['k'])
                  & ((t2['pad'] == 0) | ((t2['m'] <= self.spec_mk) & (t2['k'] <= self.spec_mk))))
            good &= (np.minimum.reduceat(g1.astype(np.int8), s1) == 1) & (np.minimum.reduceat(g2.astype(np.int8), s2) == 1)
            mb1 = t1['m'] // np.maximum(mc1, 1)
            b1 = np.add.reduceat(float(self.es) * mb1 * (t1['nn'] + t1['k']), s1)
            b2 = np.add.reduceat(float(self.es) * t2['m'] * (t2['nn'] // np.maximum(mc2, 1)), s2)
            per[ok] = b1 + b2
            ok[np.flatnonzero(ok)[~good]] = False
        t1['rt_ok'] = ok & (mc > 1); t1['tmo'] = mo; t1['tmc'] = mc; t1['per_ic'] = per

    def _tile_widths(self, t1):
        key = ('tw', int(self.rows_bytes))
        if key not in t1:
            if self.rows_bytes > 0:
                w = np.maximum(1, (self.rows_bytes // np.maximum(t1['per_ic'], 1.0)).astype(np.int64))
                t1[key] = np.ascontiguousarray(np.where(t1['rt_ok'] & (w < t1['tmc']), w, 0).astype(np.int64))
            else:
                t1[key] = np.zeros(t1['ntask'], np.int64)
        return t1[key]

    multi_out = False                    # stage 2: one product B T per (A, B) group, added into each output (S >= 1)
    rowt2 = os.environ.get('SU2CPU_ROWT2', '0') != '0'   # fused stage 2: tall NN runs (b-first steps) in row tiles (A/B switch)

    def _multi_groups(self, t2):
        """Per task, groups of stage-2 GEMMs with the same A, B and shapes (they differ in C and alpha only)."""
        off = t2['off']; ntask = len(off) - 1
        task = np.repeat(np.arange(ntask), np.diff(off))
        key = np.stack([task, t2['A'], t2['B'], t2['m'], t2['nn'], t2['k'], t2['lda'], t2['ldb'], t2['ta'].astype(np.int64),
                        t2['tb'].astype(np.int64), t2['kid'].astype(np.int64)], 1)
        o = np.lexsort(key.T[::-1])
        ks = key[o]
        new = np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)]
        gstart = np.flatnonzero(new)
        t2['gmem'] = np.ascontiguousarray(o.astype(np.int64))
        t2['goff'] = np.ascontiguousarray(np.r_[gstart, len(o)].astype(np.int64))
        gtask = ks[gstart, 0]
        t2['gt'] = np.ascontiguousarray(np.r_[0, np.cumsum(np.bincount(gtask, minlength=ntask))].astype(np.int64))
        t2['multi_stats'] = (len(o), len(gstart))

    def _blas_fp(self):
        b = _blas()
        return (b[1] if self.fp32 else b[0]), b[6]

    def _run_fused(self, t1, t2):
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid', 'pad')
        fp, lp64 = self._blas_fp()
        if self.multi_out and 'gt' in t2:
            self._L().fused_multi(t1['ntask'], _p(t1['off']), _p(t2['gt']), *[_p(t1[k_]) for k_ in keys], *[_p(t2[k_]) for k_ in keys],
                                  fp, lp64, int(self.small), int(self.variant), int(self.tile_bytes), _p(t2['goff']), _p(t2['gmem']))
            return
        L = self._L(); L.set_rowt2(int(self.rowt2))
        L.fused(t1['ntask'], _p(t1['off']), _p(t2['off']), *[_p(t1[k_]) for k_ in keys], *[_p(t2[k_]) for k_ in keys],
                     fp, lp64, int(self.small), int(self.variant), int(self.tile_bytes), _p(t1['tmo']), _p(t1['tmc']),
                     _p(self._tile_widths(t1)))

    def _run_by_output(self, c):
        if c['nseg']:
            fp, lp64 = self._blas_fp()
            self._L().gemms_by_output(c['nseg'], _p(c['seg']), *[_p(c[k]) for k in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al',
                                   'be', 'A', 'B', 'C', 'kid', 'pad')], fp, lp64, int(self.small), int(self.variant))

    def _run(self, c):
        if c['n']:
            fp, lp64 = self._blas_fp()
            self._L().gemms(c['n'], *[_p(c[k]) for k in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid', 'pad')],
                         fp, lp64, int(self.small), int(self.variant))

    def _relayout(self, src, dst, pair, back):
        a, b = pair; c = 3 - a - b
        perm = (a, c, b)
        cb, cs = self.h_cblk, self.h_cstart
        if not back and self.owned is not None:          # inputs: only the owned blocks are read by stage 1
            if getattr(self, '_in_src', None) is not self.owned:      # rebuilt when owned is replaced
                self._in_src = self.owned
                keep = np.isin(self.h_cblk, np.array(sorted(self.owned), np.int32))
                self._in_cblk, self._in_cstart = np.ascontiguousarray(self.h_cblk[keep]), np.ascontiguousarray(self.h_cstart[keep])
            cb, cs = self._in_cblk, self._in_cstart
        _lib(self.fp32).relayout(_p(src), _p(dst), _p(self.boff), _p(self.bdims), _p(cb), _p(cs), len(cb),
                                 perm[0], perm[1], perm[2], int(back), self.chunk)

    def zero(self, x):
        _lib(self.fp32).fill0(_p(x), x.size)

    def matvec(self, x, y=None, accumulate=False, timing=None, hooks=None):
        """y = H x (accumulate: y += H x).  timing: dict to accumulate seconds per phase (relayout, fill, stage1, stage2).
        hooks = (fill_input(pair, xl), take_output(pair, yl)): replace the relayouts of x into the pair layout and of the
        pair-layout product back into y (point-group sectors expand into / fold from the pair layouts; x, y unused)."""
        tm = timing if timing is not None else {}
        clock = time.perf_counter
        def lap(key, t):
            tm[key] = tm.get(key, 0.0) + clock() - t
        if hooks is None:
            if y is None:
                y = np.empty(self.dim, self.vdtype); accumulate = False
            t = clock()
            if not accumulate:
                self.zero(y)
            lap('fill', t)
        cur = None
        if self.specialize and not hasattr(self, '_kgen'):
            self._specialize()
        if self.fused_steps and not hasattr(self, 'exe3'):
            self._fuse()
        if self.by_output and not hasattr(self, 'exe2'):
            self._merge_stage2()
        steps = self.exe3 if self.fused_steps else (self.exe2 if self.by_output else self.exe)
        for pair, c1, c2 in steps:
            if pair != cur:
                t = clock()
                if cur is not None:
                    self._mix(cur, self.yl, 1)
                    hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1)
                hooks[0](pair, self.xl) if hooks else self._relayout(x, self.xl, pair, 0)
                self._mix(pair, self.xl, 0)
                lap('relayout', t); t = clock()
                if self.fused_steps and not self.multi_out and hasattr(self, '_yl_zero_seg'):
                    segs = self._yl_zero_seg.get(pair)
                    if segs is None:
                        self.zero(self.yl)
                    elif len(segs):
                        _lib(self.fp32).fill0_ranges(_p(self.yl), _p(segs), len(segs))
                else:
                    self.zero(self.yl)
                lap('fill', t)
                cur = pair
            if self.fused_steps:
                t = clock()
                if c2 is None:
                    self._run(c1)
                else:
                    self._run_fused(c1, c2)
                lap('fused', t)
                continue
            t = clock(); self._run(c1); lap('stage1', t)
            t = clock()
            if self.by_output:
                if c2 is not None:
                    self._run_by_output(c2)
            else:
                for c in c2:
                    self._run(c)
            lap('stage2', t)
        if cur is not None:
            t = clock(); self._mix(cur, self.yl, 1); hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1); lap('relayout', t)
        if hooks is None and getattr(self, 'q0_diag', False):
            if getattr(self, '_dd', None) is None:
                d = self.host.q0_diag(); assert d is not None; self._dd = np.ascontiguousarray(d, dtype=np.float64)
            t = clock(); _lib(self.fp32).diag_add(len(self._dd), _p(self.boff), _p(self.bdims), _p(self._dd), _p(x), _p(y)); lap('diag', t)
        return y

    def _mix(self, pair, v, back):
        """Pair-coupled basis changes in place (su2ed_gpu.SU2GPU._mix), C/OpenMP."""
        if pair not in self.pair_basis:
            return
        tb = self._mixtab[pair, 'out' if back else 'in']
        if tb['ntask']:
            _lib(self.fp32).mix(tb['ntask'], *[_p(tb[k_]) for k_ in ('tf', 'tp', 'tl', 'fn', 'fsib', 'fR', 'soff', 'Rp')], _p(v), int(back))

    def random(self, seed=7):
        v = np.empty(self.dim, self.vdtype); self.zero(v)          # first touch by all threads: pages spread over the sockets
        rng = np.random.default_rng(seed)
        for s in range(0, self.dim, 1 << 24):
            e = min(self.dim, s + (1 << 24)); v[s:e] = rng.standard_normal(e - s)
        return v

    def lanczos2(self, tol=1e-12, maxit=600, seed=7, steps=None):
        """Two-vector Lanczos (as su2ed_dist.SU2Dist.lanczos2): u <- H v - beta u, the product accumulating into u."""
        L = _lib(self.fp32); n = self.dim
        v = self.random(seed); u = np.empty(n, self.vdtype); self.zero(u)
        L.scal(1.0 / math.sqrt(L.dot(_p(v), _p(v), n)), _p(v), n)
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        nit = steps if steps else maxit
        for it in range(nit):
            if b:
                L.scal(-b, _p(u), n)
            t = time.time(); self.matvec(v, u, accumulate=True); tmv += time.time() - t
            a = L.dot(_p(v), _p(u), n)
            b = math.sqrt(L.axpy_nrm2(_p(v), _p(u), a, n))
            al.append(a); be.append(b)
            if not steps and it >= 3:
                e = float(eigvalsh_tridiagonal(np.asarray(al, dtype=np.float64), np.asarray(be[:-1], dtype=np.float64), select='i', select_range=(0, 0))[0])
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv
                last = e
            L.scal(1.0 / b, _p(u), n)
            v, u = u, v
        e = float(eigvalsh_tridiagonal(np.asarray(al, dtype=np.float64), np.asarray(be[:-1], dtype=np.float64), select='i', select_range=(0, 0))[0]) if len(al) >= 2 else float(al[0])
        return e, nit, time.time() - t0, tmv


if __name__ == '__main__':
    a = sys.argv[1:]
    A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
    K = int(a[5]) if len(a) > 5 and a[5] != '-' else None
    mode = a[6] if len(a) > 6 else '600'          # maximum steps to convergence, or 'steps:N' for exactly N steps (timing)
    t0 = time.time()
    E = SU2CPU(A1, A2, K=K, Stot=St, log=lambda *x: None)
    setup = time.time() - t0
    x = E.random(1)
    s = time.time(); y = E.matvec(x); first = time.time() - s     # includes the lazy plan steps (fused tasks)
    best = math.inf
    for _ in range(int(os.environ.get('SU2CPU_REPS', '3'))):
        s = time.time(); E.matvec(x, y); best = min(best, time.time() - s)
    del x, y
    e, it, tl, tmv = E.lanczos2(steps=int(mode[6:])) if mode.startswith('steps:') else E.lanczos2(maxit=int(mode))
    gemms = sum(c1['n'] + sum(c['n'] for c in c2) for _, c1, c2 in E.exe)
    print(json.dumps(dict(cluster=[A1, A2], S=St, K=K, dim=int(E.dim), threads=int(os.environ.get('OMP_NUM_THREADS', '0') or 0),
                          blas=os.path.basename(_blas()[3]), setup_s=round(setup, 2), first_product_s=round(first, 2), product_s=round(best, 4), gemms=int(gemms),
                          energy=float(e), steps=it, lanczos_s=round(tl, 2), product_s_in_lanczos=round(tmv, 2),
                          max_rss_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
