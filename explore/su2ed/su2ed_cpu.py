#!/usr/bin/env python3
"""su2ed on the CPU: the plan of su2ed_gpu (built by the same code, host addresses instead of device pointers), executed
by C/OpenMP code generated and compiled through edc.compile_source.  Every GEMM calls the ILP64 dgemm of the OpenBLAS
bundled with NumPy, found at run time and passed to the C code as a function address (no link step, no extra package);
OpenBLAS runs single-threaded inside the OpenMP loop.  Relayouts, zero fills and the Lanczos vector operations are C/OpenMP
too (no NumPy temporaries).

    python explore/su2ed/su2ed_cpu.py A1x A1y A2x A2y S [K|-] [maxit|steps:N]   ground state (two-vector Lanczos), one JSON line
"""
import ctypes, glob, json, math, os, re, resource, sys, time
import numpy as np
import scipy.sparse as _sp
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
typedef void (*dgemm_t)(const char*, const char*, const int64_t*, const int64_t*, const int64_t*, const double*,
                        const double*, const int64_t*, const double*, const int64_t*, const double*, double*, const int64_t*);
/* column-major C = al op(A) op(B) + be C without a library call.  variant 0: plain triple loop (any ta, tb);
   1: the plan's two forms with OpenMP simd inner loops (ta=1 tb=0: dot of contiguous columns; ta=0 tb=0: axpy);
   2: ta=1 tb=0 with four output columns at a time (one load of A feeds four scalar FMA chains), ta=0 tb=0 as in 1. */
static void gemm_plain(int ta, int tb, int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda,
                       const double* B, int64_t ldb, double be, double* C, int64_t ldc) {
    for (int64_t j = 0; j < n; j++)
        for (int64_t i = 0; i < m; i++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++)
                s += (ta ? A[p + i * lda] : A[i + p * lda]) * (tb ? B[j + p * ldb] : B[p + j * ldb]);
            C[i + j * ldc] = be == 0.0 ? al * s : al * s + be * C[i + j * ldc];
        }
}
static void gemm_nn_axpy(int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda, const double* B,
                         int64_t ldb, double be, double* C, int64_t ldc) {
    for (int64_t j = 0; j < n; j++) {
        double* c = C + j * ldc;
        if (be == 0.0) { for (int64_t i = 0; i < m; i++) c[i] = 0.0; }
        else if (be != 1.0) { for (int64_t i = 0; i < m; i++) c[i] *= be; }
        for (int64_t p = 0; p < k; p++) {
            const double t = al * B[p + j * ldb]; const double* a = A + p * lda;
            #pragma omp simd
            for (int64_t i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}
static void gemm_tn_simd(int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda, const double* B,
                         int64_t ldb, double be, double* C, int64_t ldc) {
    for (int64_t j = 0; j < n; j++) {
        const double* b = B + j * ldb; double* c = C + j * ldc;
        for (int64_t i = 0; i < m; i++) {
            const double* a = A + i * lda; double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int64_t p = 0; p < k; p++) s += a[p] * b[p];
            c[i] = be == 0.0 ? al * s : al * s + be * c[i];
        }
    }
}
static void gemm_tn_block4(int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda, const double* B,
                           int64_t ldb, double be, double* C, int64_t ldc) {
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const double *b0 = B + j * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
        double *c0 = C + j * ldc, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
        for (int64_t i = 0; i < m; i++) {
            const double* a = A + i * lda; double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int64_t p = 0; p < k; p++) { double ap = a[p]; s0 += ap * b0[p]; s1 += ap * b1[p]; s2 += ap * b2[p]; s3 += ap * b3[p]; }
            if (be == 0.0) { c0[i] = al * s0; c1[i] = al * s1; c2[i] = al * s2; c3[i] = al * s3; }
            else { c0[i] = al * s0 + be * c0[i]; c1[i] = al * s1 + be * c1[i]; c2[i] = al * s2 + be * c2[i]; c3[i] = al * s3 + be * c3[i]; }
        }
    }
    for (; j < n; j++) {
        const double* b = B + j * ldb; double* c = C + j * ldc;
        for (int64_t i = 0; i < m; i++) {
            const double* a = A + i * lda; double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += a[p] * b[p];
            c[i] = be == 0.0 ? al * s : al * s + be * c[i];
        }
    }
}
static void small_gemm(int variant, int ta, int tb, int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda,
                       const double* B, int64_t ldb, double be, double* C, int64_t ldc) {
    if (variant == 0 || (ta && tb) || (!ta && tb)) { gemm_plain(ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    if (!ta) { gemm_nn_axpy(m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    if (variant == 1) gemm_tn_simd(m, n, k, al, A, lda, B, ldb, be, C, ldc);
    else gemm_tn_block4(m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
typedef void (*kfun_t)(int64_t, int64_t, int64_t, double, const double*, int64_t, const double*, int64_t, double, double*, int64_t,
                       int64_t, int64_t);   /* ..., ng, gs: ng groups of n columns, group g starts at column g gs */
/*KERNELS*/
static void k_none(int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda, const double* B, int64_t ldb,
                   double be, double* C, int64_t ldc, int64_t ng, int64_t gs) { (void)m; (void)n; (void)k; (void)al; (void)A; (void)lda; (void)B; (void)ldb; (void)be; (void)C; (void)ldc; (void)ng; (void)gs; }
static const kfun_t KT_DEFAULT[] = {k_none};
static const int KF_DEFAULT[] = {0};
#ifndef KT
#define KT KT_DEFAULT
#define KF KF_DEFAULT
#endif
/*END KERNELS*/
/* call kernel id of the table (tests) */
void kcall(int id, int64_t m, int64_t n, int64_t k, double al, const double* A, int64_t lda, const double* B, int64_t ldb, double be,
           double* C, int64_t ldc, int64_t ng, int64_t gs) { KT[id](m, n, k, al, A, lda, B, ldb, be, C, ldc, ng, gs); }
/* one grouped call: GEMMs with disjoint outputs, run concurrently; m n k <= small: inline kernel, else the BLAS dgemm */
void gemms(int64_t n, const int8_t* ta, const int8_t* tb, const int64_t* m, const int64_t* nn, const int64_t* k,
           const int64_t* lda, const int64_t* ldb, const int64_t* ldc, const double* al, const double* be,
           const int64_t* A, const int64_t* B, const int64_t* C, const int32_t* kid, void* fp, int64_t small, int variant) {
    dgemm_t f = (dgemm_t)fp;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int64_t i = 0; i < n; i++) {
        if (kid[i] >= 0) { KT[kid[i]](m[i], nn[i], k[i], al[i], (const double*)A[i], lda[i], (const double*)B[i], ldb[i], be[i],
                                      (double*)C[i], ldc[i], 1, 0); continue; }
        if (m[i] * nn[i] * k[i] <= small) {
            small_gemm(variant, ta[i], tb[i], m[i], nn[i], k[i], al[i], (const double*)A[i], lda[i], (const double*)B[i], ldb[i], be[i],
                       (double*)C[i], ldc[i]);
            continue;
        }
        char a = ta[i] ? 'T' : 'N', b = tb[i] ? 'T' : 'N';
        f(&a, &b, &m[i], &nn[i], &k[i], &al[i], (const double*)A[i], &lda[i], (const double*)B[i], &ldb[i], &be[i],
          (double*)C[i], &ldc[i]);
    }
}
/* stage 2 by output block: seg[s]..seg[s+1] are the GEMMs that write one output block; one thread runs them in order,
   so the block stays in cache between contributions and no colour barriers are needed */
void gemms_by_output(int64_t nseg, const int64_t* seg, const int8_t* ta, const int8_t* tb, const int64_t* m, const int64_t* nn,
                     const int64_t* k, const int64_t* lda, const int64_t* ldb, const int64_t* ldc, const double* al,
                     const double* be, const int64_t* A, const int64_t* B, const int64_t* C, const int32_t* kid, void* fp, int64_t small,
                     int variant) {
    dgemm_t f = (dgemm_t)fp;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t s = 0; s < nseg; s++)
        for (int64_t i = seg[s]; i < seg[s + 1]; i++) {
            if (kid[i] >= 0) { KT[kid[i]](m[i], nn[i], k[i], al[i], (const double*)A[i], lda[i], (const double*)B[i], ldb[i], be[i],
                                          (double*)C[i], ldc[i], 1, 0); continue; }
            if (m[i] * nn[i] * k[i] <= small) {
                small_gemm(variant, ta[i], tb[i], m[i], nn[i], k[i], al[i], (const double*)A[i], lda[i], (const double*)B[i],
                           ldb[i], be[i], (double*)C[i], ldc[i]);
                continue;
            }
            char a = ta[i] ? 'T' : 'N', b = tb[i] ? 'T' : 'N';
            f(&a, &b, &m[i], &nn[i], &k[i], &al[i], (const double*)A[i], &lda[i], (const double*)B[i], &ldb[i], &be[i],
              (double*)C[i], &ldc[i]);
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
/* one GEMM through a kernel (kid >= 0), the inline loops or the BLAS dgemm */
static inline void one_gemm(dgemm_t f, int64_t small, int variant, int kid, int ta, int tb, int64_t m, int64_t n, int64_t k,
                            double al, const double* A, int64_t lda, const double* B, int64_t ldb, double be, double* C,
                            int64_t ldc) {
    if (m == 0 || n == 0) return;
    if (kid >= 0) { KT[kid](m, n, k, al, A, lda, B, ldb, be, C, ldc, 1, 0); return; }
    if (m * n * k <= small) { small_gemm(variant, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); return; }
    char a = ta ? 'T' : 'N', b = tb ? 'T' : 'N';
    f(&a, &b, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C, &ldc);
}
/* fused step: task t runs its stage-1 GEMMs (producing T blocks) and then the stage-2 GEMMs that consume them, in
   order; tasks write disjoint outputs (dependency analysis at plan time), so one thread per task and T stays in cache */
void fused(int64_t ntask, const int64_t* o1, const int64_t* o2,
           const int8_t* ta1, const int8_t* tb1, const int64_t* m1, const int64_t* n1, const int64_t* k1, const int64_t* lda1,
           const int64_t* ldb1, const int64_t* ldc1, const double* al1, const double* be1, const int64_t* A1, const int64_t* B1,
           const int64_t* C1, const int32_t* kid1,
           const int8_t* ta2, const int8_t* tb2, const int64_t* m2, const int64_t* n2, const int64_t* k2, const int64_t* lda2,
           const int64_t* ldb2, const int64_t* ldc2, const double* al2, const double* be2, const int64_t* A2, const int64_t* B2,
           const int64_t* C2, const int32_t* kid2, void* fp, int64_t small, int variant, int64_t tile_bytes,
           const int64_t* tmo, const int64_t* tmc, const int64_t* tw) {
    dgemm_t f = (dgemm_t)fp;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        double tb0 = BUSY_ON ? omp_get_wtime() : 0.0;
        if (tw[t] > 0) {
            /* row tiles: the task's T blocks all have mo columns and mc row groups of mb_tau rows (row r = ic mb + ib); for
               ic in [i0, i0 + w) the stage-1 rows of every T block are computed and at once consumed by the stage-2 GEMMs,
               whose columns j = ic + mc s are mo groups of w columns, mc apart.  X is read once, T stays in cache. */
            int64_t mo = tmo[t], mc = tmc[t], w = tw[t];
            for (int64_t i0 = 0; i0 < mc; i0 += w) {
                int64_t wi = mc - i0 < w ? mc - i0 : w;
                for (int64_t i = o1[t]; i < o1[t + 1]; i++) {
                    int64_t mb = m1[i] / mc;
                    int kk = (kid1[i] >= 0 && KF[kid1[i]] == 1) ? kid1[i] : -1;    /* family 1: m at run time */
                    one_gemm(f, small, variant, kk, ta1[i], tb1[i], wi * mb, n1[i], k1[i], al1[i], (const double*)A1[i] + i0 * mb,
                             lda1[i], (const double*)B1[i], ldb1[i], be1[i], (double*)C1[i] + i0 * mb, ldc1[i]);
                }
                for (int64_t r = o2[t]; r < o2[t + 1]; r++) {
                    const double* Bp = (const double*)B2[r] + i0 * ldb2[r]; double* Cp = (double*)C2[r] + i0 * ldc2[r];
                    if (kid2[r] >= 0 && KF[kid2[r]] == 2) {                          /* family 2: groups inside the kernel */
                        KT[kid2[r]](m2[r], wi, k2[r], al2[r], (const double*)A2[r], lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r], mo, mc);
                        continue;
                    }
                    for (int64_t g = 0; g < mo; g++)
                        one_gemm(f, small, variant, -1, ta2[r], tb2[r], m2[r], wi, k2[r], al2[r], (const double*)A2[r], lda2[r],
                                 Bp + g * mc * ldb2[r], ldb2[r], be2[r], Cp + g * mc * ldc2[r], ldc2[r]);
                }
            }
            if (BUSY_ON) BUSY[omp_get_thread_num() & 1023] += omp_get_wtime() - tb0;
            continue;
        }
        for (int64_t i = o1[t]; i < o1[t + 1]; i++) {
            if (kid1[i] >= 0) { KT[kid1[i]](m1[i], n1[i], k1[i], al1[i], (const double*)A1[i], lda1[i], (const double*)B1[i], ldb1[i],
                                            be1[i], (double*)C1[i], ldc1[i], 1, 0); continue; }
            if (m1[i] * n1[i] * k1[i] <= small) { small_gemm(variant, ta1[i], tb1[i], m1[i], n1[i], k1[i], al1[i], (const double*)A1[i],
                                                             lda1[i], (const double*)B1[i], ldb1[i], be1[i], (double*)C1[i], ldc1[i]); continue; }
            char a = ta1[i] ? 'T' : 'N', b = tb1[i] ? 'T' : 'N';
            f(&a, &b, &m1[i], &n1[i], &k1[i], &al1[i], (const double*)A1[i], &lda1[i], (const double*)B1[i], &ldb1[i], &be1[i],
              (double*)C1[i], &ldc1[i]);
        }
        /* stage 2: runs of GEMMs with the same output block (sorted by output); with tile_bytes > 0 and more than one
           contribution, the output columns go in tiles of about tile_bytes, every contribution applied to a tile before
           the next tile, so the tile stays in cache (one output read and write per tile instead of per contribution) */
        int64_t i = o2[t];
        while (i < o2[t + 1]) {
            int64_t e = i + 1;
            while (e < o2[t + 1] && C2[e] == C2[i] && n2[e] == n2[i] && ldc2[e] == ldc2[i]) e++;
            int64_t nc = n2[i], nt = tile_bytes > 0 ? tile_bytes / (8 * (m2[i] > 0 ? m2[i] : 1)) : nc;
            if (ROWT2 && tile_bytes > 0 && e - i >= 2) {
                int rows = 1;
                for (int64_t r = i; r < e; r++)
                    if (ta2[r] || tb2[r] || m2[r] != m2[i] || (kid2[r] >= 0 && KF[kid2[r]] != 1)) { rows = 0; break; }
                int64_t mr = m2[i], mt = tile_bytes / (8 * (nc > 0 ? nc : 1));
                mt = (mt / 8) * 8; if (mt < 8) mt = 8;
                if (rows && mr > nc && mt < mr) {                         /* tall outputs only; wide ones keep column tiles */
                    for (int64_t i0 = 0; i0 < mr; i0 += mt) {
                        int64_t w = mr - i0 < mt ? mr - i0 : mt;
                        for (int64_t r = i; r < e; r++)
                            one_gemm(f, small, variant, kid2[r], 0, 0, w, nc, k2[r], al2[r], (const double*)A2[r] + i0, lda2[r],
                                     (const double*)B2[r], ldb2[r], be2[r], (double*)C2[r] + i0, ldc2[r]);
                    }
                    i = e; continue;
                }
            }
            if (nt < 8) nt = 8;
            for (int64_t r = i; r < e; r++) if (tb2[r] || (kid2[r] >= 0 && KF[kid2[r]] == 1)) nt = nc;   /* op(B) = B; family-1 kernels: n fixed */
            if (e - i < 2 || nt >= nc) nt = nc;
            for (int64_t j0 = 0; j0 < nc; j0 += nt) {
                int64_t w = nc - j0 < nt ? nc - j0 : nt;
                for (int64_t r = i; r < e; r++) {
                    const double* Bp = (const double*)B2[r] + j0 * ldb2[r]; double* Cp = (double*)C2[r] + j0 * ldc2[r];
                    if (kid2[r] >= 0) { KT[kid2[r]](m2[r], w, k2[r], al2[r], (const double*)A2[r], lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r], 1, 0);
                                        continue; }
                    if (m2[r] * w * k2[r] <= small) { small_gemm(variant, ta2[r], tb2[r], m2[r], w, k2[r], al2[r], (const double*)A2[r],
                                                                 lda2[r], Bp, ldb2[r], be2[r], Cp, ldc2[r]); continue; }
                    char a = ta2[r] ? 'T' : 'N', b = tb2[r] ? 'T' : 'N';
                    f(&a, &b, &m2[r], &w, &k2[r], &al2[r], (const double*)A2[r], &lda2[r], Bp, &ldb2[r], &be2[r], Cp, &ldc2[r]);
                }
            }
            i = e;
        }
        if (BUSY_ON) BUSY[omp_get_thread_num() & 1023] += omp_get_wtime() - tb0;
    }
}
/* fused step with multi-output stage 2: the stage-2 GEMMs of a task with the same A and B (the same product B T, one
   per output intermediate spin t12) form a group; per column tile the product Z is formed once into a thread-local
   buffer (kept in cache) and alpha_r Z is added into every output of the group.  Groups of one GEMM run as before. */
void fused_multi(int64_t ntask, const int64_t* o1, const int64_t* gt,
           const int8_t* ta1, const int8_t* tb1, const int64_t* m1, const int64_t* n1, const int64_t* k1, const int64_t* lda1,
           const int64_t* ldb1, const int64_t* ldc1, const double* al1, const double* be1, const int64_t* A1, const int64_t* B1,
           const int64_t* C1, const int32_t* kid1,
           const int8_t* ta2, const int8_t* tb2, const int64_t* m2, const int64_t* n2, const int64_t* k2, const int64_t* lda2,
           const int64_t* ldb2, const int64_t* ldc2, const double* al2, const double* be2, const int64_t* A2, const int64_t* B2,
           const int64_t* C2, const int32_t* kid2, void* fp, int64_t small, int variant, int64_t tile_bytes,
           const int64_t* goff, const int64_t* gmem) {
    dgemm_t f = (dgemm_t)fp;
    int64_t zcap = tile_bytes / 8 > 4096 ? tile_bytes / 8 : 4096;
    #pragma omp parallel
    {
        double* Z = (double*)malloc(sizeof(double) * zcap);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < ntask; t++) {
            for (int64_t i = o1[t]; i < o1[t + 1]; i++)
                one_gemm(f, small, variant, kid1[i], ta1[i], tb1[i], m1[i], n1[i], k1[i], al1[i], (const double*)A1[i], lda1[i],
                         (const double*)B1[i], ldb1[i], be1[i], (double*)C1[i], ldc1[i]);
            for (int64_t g = gt[t]; g < gt[t + 1]; g++) {
                int64_t r0 = gmem[goff[g]], nm = goff[g + 1] - goff[g];
                if (nm == 1 || ta2[r0] || tb2[r0]) {           /* single GEMM, or a transposed form: each on its own */
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q];
                        one_gemm(f, small, variant, kid2[r], ta2[r], tb2[r], m2[r], n2[r], k2[r], al2[r], (const double*)A2[r],
                                 lda2[r], (const double*)B2[r], ldb2[r], be2[r], (double*)C2[r], ldc2[r]);
                    }
                    continue;
                }
                int64_t m = m2[r0], nc = n2[r0];
                int64_t w = zcap / (m > 0 ? m : 1); if (w < 1) w = 1; if (w > nc) w = nc;
                if (kid2[r0] >= 0 && KF[kid2[r0]] == 1) w = nc;   /* family-1 kernel: n fixed at compile time */
                if (m * w > zcap) {                                   /* does not fit the buffer: each on its own */
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q];
                        one_gemm(f, small, variant, kid2[r], ta2[r], tb2[r], m2[r], n2[r], k2[r], al2[r], (const double*)A2[r],
                                 lda2[r], (const double*)B2[r], ldb2[r], be2[r], (double*)C2[r], ldc2[r]);
                    }
                    continue;
                }
                for (int64_t j0 = 0; j0 < nc; j0 += w) {
                    int64_t wj = nc - j0 < w ? nc - j0 : w;
                    one_gemm(f, small, variant, kid2[r0], ta2[r0], tb2[r0], m, wj, k2[r0], 1.0, (const double*)A2[r0], lda2[r0],
                             (const double*)B2[r0] + j0 * ldb2[r0], ldb2[r0], 0.0, Z, m);
                    for (int64_t q = goff[g]; q < goff[g + 1]; q++) {
                        int64_t r = gmem[q]; double a = al2[r], b = be2[r];
                        double* Cp = (double*)C2[r] + j0 * ldc2[r];
                        for (int64_t j = 0; j < wj; j++) {
                            double* c = Cp + j * ldc2[r]; const double* z = Z + j * m;
                            if (b == 1.0) { for (int64_t ii = 0; ii < m; ii++) c[ii] += a * z[ii]; }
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
void relayout(const double* src, double* dst, const int64_t* boff, const int32_t* dims, const int32_t* cblk,
              const int64_t* cstart, int64_t nchunk, int p0, int p1, int p2, int back, int64_t chunk) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nchunk; c++) {
        int b = cblk[c]; int64_t o = boff[b], s0 = cstart[c];
        int64_t m[3] = {dims[3 * b], dims[3 * b + 1], dims[3 * b + 2]};
        int64_t n = m[0] * m[1] * m[2], e = s0 + chunk < n ? s0 + chunk : n;
        for (int64_t i = s0; i < e; i++) {
            int64_t r = i, a[3];
            a[2] = r % m[2]; r /= m[2]; a[1] = r % m[1]; a[0] = r / m[1];
            int64_t j = (a[p0] * m[p1] + a[p1]) * m[p2] + a[p2];
            if (back) dst[o + i] += src[o + j]; else dst[o + j] = src[o + i];
        }
    }
}
/* y[rowmap ? rowmap[r] : r] = sum_j val[j] x[idx[j]] over the CSR rows r (point-group expansion and fold) */
void csr_mv(int64_t nrow, const int64_t* indptr, const int64_t* idx, const double* val, const double* x, double* y,
            const int64_t* rowmap) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < nrow; r++) {
        double s = 0.0;
        for (int64_t j = indptr[r]; j < indptr[r + 1]; j++) s += val[j] * x[idx[j]];
        y[rowmap ? rowmap[r] : r] = s;
    }
}
/* y += d[b] x on every block b (q = 0 terms as a diagonal) */
void diag_add(int64_t nb, const int64_t* boff, const int32_t* dims, const double* d, const double* x, double* y) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t b = 0; b < nb; b++) {
        int64_t o = boff[b], n = (int64_t)dims[3 * b] * dims[3 * b + 1] * dims[3 * b + 2]; double v = d[b];
        for (int64_t i = 0; i < n; i++) y[o + i] += v * x[o + i];
    }
}
int max_threads(void) { return omp_get_max_threads(); }
void set_threads(int n) { omp_set_num_threads(n); }
/* pair-coupled basis: in place over the siblings of every family task (f, p0, len): x_j = sum_i R[j, i] x_i (trans 0) or
   x_i = sum_j R[j, i] x_j (trans 1), n <= 16 siblings, positions in pieces of MIXC */
#define MIXC 512
void mix(int64_t ntask, const int64_t* tf, const int64_t* tp, const int64_t* tl, const int32_t* fn, const int64_t* fsib,
         const int64_t* fR, const int64_t* soff, const double* Rp, double* x, int trans) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t f = tf[t], p0 = tp[t], len = tl[t]; int n = fn[f];
        const double* R = Rp + fR[f]; const int64_t* so = soff + fsib[f];
        double v[16][MIXC], w[MIXC];
        for (int64_t q0 = 0; q0 < len; q0 += MIXC) {
            int64_t m = len - q0 < MIXC ? len - q0 : MIXC;
            for (int i = 0; i < n; i++) memcpy(v[i], x + so[i] + p0 + q0, sizeof(double) * m);
            for (int j = 0; j < n; j++) {
                for (int64_t p = 0; p < m; p++) w[p] = 0.0;
                for (int i = 0; i < n; i++) {
                    double r = trans ? R[i * n + j] : R[j * n + i];
                    for (int64_t p = 0; p < m; p++) w[p] += r * v[i][p];
                }
                memcpy(x + so[j] + p0 + q0, w, sizeof(double) * m);
            }
        }
    }
}
void fill0(double* x, int64_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) x[i] = 0.0;
}
double dot(const double* x, const double* y, int64_t n) {
    double s = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (int64_t i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}
void axpby(double a, const double* x, double b, double* y, int64_t n) {   /* y = a x + b y */
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) y[i] = a * x[i] + b * y[i];
}
void scal(double a, double* y, int64_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) y[i] *= a;
}
'''

_LIB = None
_BLAS = None


def _bind(lib):
    P, I64, D = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
    lib.gemms.argtypes = [I64] + [P] * 14 + [P, I64, ctypes.c_int]
    lib.gemms_by_output.argtypes = [I64, P] + [P] * 14 + [P, I64, ctypes.c_int]
    lib.fused.argtypes = [I64, P, P] + [P] * 14 + [P] * 14 + [P, I64, ctypes.c_int, I64, P, P, P]
    lib.fused_multi.argtypes = [I64, P, P] + [P] * 14 + [P] * 14 + [P, I64, ctypes.c_int, I64, P, P]
    lib.relayout.argtypes = [P, P, P, P, P, P, I64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, I64]
    lib.fill0.argtypes = [P, I64]
    lib.csr_mv.argtypes = [I64, P, P, P, P, P, P]
    lib.diag_add.argtypes = [I64, P, P, P, P, P]
    lib.dot.argtypes = [P, P, I64]; lib.dot.restype = D
    lib.axpby.argtypes = [D, P, D, P, I64]
    lib.scal.argtypes = [D, P, I64]
    lib.max_threads.restype = ctypes.c_int
    lib.set_threads.argtypes = [ctypes.c_int]
    lib.kcall.argtypes = [ctypes.c_int, I64, I64, I64, D, P, I64, P, I64, D, P, I64, I64, I64]
    lib.busy_reset.argtypes = [ctypes.c_int]
    lib.busy_get.argtypes = [ctypes.c_int]; lib.busy_get.restype = D
    lib.set_rowt2.argtypes = [ctypes.c_int]
    lib.mix.argtypes = [I64, P, P, P, P, P, P, P, P, P, ctypes.c_int]
    return lib


def _lib():
    global _LIB
    if _LIB is None:
        lib, _, _ = edc.compile_source(_SRC, tag='su2cpu')
        _bind(lib)
        # OpenBLAS is called from every OpenMP thread at once; more threads than its build's MAX_THREADS can crash it
        # (seen with 128 threads on the 2 x 32-core Ice Lake nodes: segfault).  Cap the OpenMP threads at that number.
        cap = _blas()[4]
        if cap > 0 and lib.max_threads() > cap:
            lib.set_threads(cap)
        _LIB = lib
    return _LIB


_KLIBS = {}


def _klib(gen):
    """The library with generated shape-specialised kernels gen (C source defining them and KT), compiled once per source."""
    if not gen:
        return _lib()
    if gen not in _KLIBS:
        _lib()
        src = _SRC.replace('/*KERNELS*/', gen)
        lib, _, _ = edc.compile_source(src, tag='su2cpuk')
        _KLIBS[gen] = _bind(lib)
    return _KLIBS[gen]


def _blas():
    """(address of the ILP64 dgemm, library) of the OpenBLAS bundled with NumPy; its own threading set to one thread."""
    global _BLAS
    if _BLAS is None:
        d = os.path.join(os.path.dirname(np.__file__), '..', 'numpy.libs')
        cands = sorted(glob.glob(os.path.join(d, '*openblas*.so*')))
        if not cands:
            raise RuntimeError('no OpenBLAS bundled with NumPy found in ' + d)
        L = ctypes.CDLL(cands[0])
        fp = ctypes.cast(L.scipy_dgemm_64_, ctypes.c_void_p).value
        for name in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads_64_'):
            if hasattr(L, name):
                getattr(L, name)(ctypes.c_int(1)); break
        nth = L.scipy_openblas_get_num_threads64_() if hasattr(L, 'scipy_openblas_get_num_threads64_') else -1
        cap = -1                                  # MAX_THREADS of the OpenBLAS build (from its configuration string)
        for name in ('scipy_openblas_get_config64_', 'scipy_openblas_get_config_64_', 'openblas_get_config64_'):
            if hasattr(L, name):
                f = getattr(L, name); f.restype = ctypes.c_char_p
                m_ = re.search(r'MAX_THREADS=(\d+)', (f() or b'').decode(errors='replace'))
                cap = int(m_.group(1)) if m_ else -1
                break
        _BLAS = (fp, L, cands[0], nth, cap)
    return _BLAS


def _p(a):
    return a.ctypes.data


def _gen_kernels(classes):
    """C source of shape-specialised NN kernels (column-major, C = al A B + be C) and their table KT.
    (2, M, K): m = M, k = K constant, n at run time; al A packed with rows padded by zeros to V = ceil(M / 8) vectors;
               register blocks of all V vectors x JW columns (V JW <= 24 accumulators; per p: V vector loads, JW
               broadcasts, V JW FMAs), then single columns; only the M valid rows are stored.
    (1, N, K): n = N, k = K constant, m at run time; al B packed (K x N); register blocks of 16 rows (2 vectors) x up to
               12 columns, the N columns split evenly (24 accumulators; per p: 2 vector loads, up to 12 broadcasts), then
               8-row blocks and scalar rows.
    GCC vector extensions (8 doubles), unaligned loads through an aligned(8) type, so the source builds on AVX2 too."""
    out = ['typedef double v8 __attribute__((vector_size(64)));',
           'typedef double v8u __attribute__((vector_size(64), aligned(8), may_alias));']
    names = []
    for fam, a, b in classes:
        if fam == 2:
            M, K = a, b
            V = (M + 7) // 8; R = M - 8 * (V - 1)        # vectors per column (A padded with zero rows), lanes in the last
            W8 = 8 * V
            jw = lambda v: 8 if v <= 3 else 6 if v == 4 else 4 if v <= 6 else 3 if v <= 8 else 2   # v * jw <= 24 accumulators
            chunks = [(0, V)] if V <= 12 else [(q0, min(12, V - q0)) for q0 in range(0, V, 12)]
            JW = jw(max(v for _, v in chunks))
            nm = f's2_{M}_{K}'; names.append(nm)
            L = [f'static void {nm}(int64_t m, int64_t n, int64_t k, double al, const double* restrict A, int64_t lda,',
                 '        const double* restrict B, int64_t ldb, double be, double* restrict C, int64_t ldc, int64_t ng, int64_t gs) {',
                 '    (void)m; (void)k;',
                 f'    double ap[{K * W8}] __attribute__((aligned(64)));      /* al A, column p at ap + p {W8}, zero rows {M}..{W8 - 1} */',
                 f'    for (int p = 0; p < {K}; p++) {{ for (int i = 0; i < {M}; i++) ap[p * {W8} + i] = A[i + p * lda] * al;'
                 f' for (int i = {M}; i < {W8}; i++) ap[p * {W8} + i] = 0.0; }}',
                 '    for (int64_t g = 0; g < ng; g++) {',
                 '    const double* Bg = B + g * gs * ldb; double* Cg = C + g * gs * ldc;',
                 '    int64_t j = 0;']
            for jwb in ((JW, 1) if JW > 1 else (1,)):
                L.append(f'    for (; j + {jwb} <= n; j += {jwb}) {{')
                L.append(f'        const double* bc[{jwb}]; _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) bc[t] = Bg + (j + t) * ldb;')
                for (q0, v) in chunks:
                    L.append('        {')
                    L.append(f'            v8 acc[{v}][{jwb}];')
                    L.append(f'            _Pragma("GCC unroll 12") for (int q = 0; q < {v}; q++) _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) acc[q][t] = (v8){{0}};')
                    L.append(f'            for (int p = 0; p < {K}; p++) {{')
                    L.append(f'                const double* a = ap + p * {W8} + {8 * q0};')
                    L.append(f'                v8 av[{v}]; _Pragma("GCC unroll 12") for (int q = 0; q < {v}; q++) av[q] = *(const v8*)(a + 8 * q);')
                    L.append(f'                _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) {{ const double x = bc[t][p]; '
                             f'_Pragma("GCC unroll 12") for (int q = 0; q < {v}; q++) acc[q][t] += av[q] * x; }}')
                    L.append('            }')
                    full = v if (q0 + v < V or R == 8) else v - 1
                    L.append(f'            _Pragma("GCC unroll 8") for (int t = 0; t < {jwb}; t++) {{')
                    if full:
                        L.append(f'                _Pragma("GCC unroll 12") for (int q = 0; q < {full}; q++) {{')
                        L.append(f'                    v8u* cq = (v8u*)(Cg + (j + t) * ldc + {8 * q0} + 8 * q);')
                        L.append('                    if (be == 0.0) *cq = acc[q][t]; else if (be == 1.0) *cq += acc[q][t]; else *cq = acc[q][t] + *cq * be;')
                        L.append('                }')
                    if full < v:                          # last vector: only R valid rows
                        L.append(f'                double* cr = Cg + (j + t) * ldc + {8 * (V - 1)};')
                        L.append(f'                _Pragma("GCC unroll 8") for (int r = 0; r < {R}; r++) cr[r] = be == 0.0 ? acc[{v - 1}][t][r] : acc[{v - 1}][t][r] + be * cr[r];')
                    L.append('            }')
                    L.append('        }')
                L.append('    }')
            L.append('    }')
            L.append('}')
        else:
            N, K = a, b
            nch = (N + 11) // 12; w0 = (N + nch - 1) // nch                    # column chunks of up to 12, split evenly
            cols = [(c0, min(w0, N - c0)) for c0 in range(0, N, w0)]
            nm = f's1_{N}_{K}'; names.append(nm)
            L = [f'static void {nm}(int64_t m, int64_t n, int64_t k, double al, const double* restrict A, int64_t lda,',
                 '        const double* restrict B, int64_t ldb, double be, double* restrict C, int64_t ldc, int64_t ng, int64_t gs) {',
                 '    (void)n; (void)k; (void)ng; (void)gs;',
                 f'    double bp[{K}][{N}];',
                 f'    for (int p = 0; p < {K}; p++) for (int j = 0; j < {N}; j++) bp[p][j] = B[p + j * ldb] * al;',
                 '    int64_t i = 0;']
            for RV in (2, 1):                              # row blocks of 16, then 8
                L.append(f'    for (; i + {8 * RV} <= m; i += {8 * RV}) {{')
                for (c0, w) in cols:
                    L.append('        {')
                    L.append(f'            v8 acc[{RV}][{w}];')
                    L.append(f'            _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) acc[q][t] = (v8){{0}};')
                    L.append(f'            for (int p = 0; p < {K}; p++) {{')
                    L.append(f'                v8 av[{RV}]; _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) av[q] = *(const v8u*)(A + i + 8 * q + p * lda);')
                    L.append(f'                _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) {{ const double x = bp[p][{c0} + t]; '
                             f'_Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) acc[q][t] += av[q] * x; }}')
                    L.append('            }')
                    L.append(f'            _Pragma("GCC unroll 16") for (int t = 0; t < {w}; t++) _Pragma("GCC unroll 16") for (int q = 0; q < {RV}; q++) {{')
                    L.append(f'                v8u* cj = (v8u*)(C + i + 8 * q + ({c0} + t) * ldc);')
                    L.append('                if (be == 0.0) *cj = acc[q][t]; else if (be == 1.0) *cj += acc[q][t]; else *cj = acc[q][t] + *cj * be;')
                    L.append('            }')
                    L.append('        }')
                L.append('    }')
            L += ['    for (; i < m; i++)',
                  f'        for (int j = 0; j < {N}; j++) {{',
                  '            double s = 0.0;',
                  f'            for (int p = 0; p < {K}; p++) s += A[i + p * lda] * bp[p][j];',
                  '            C[i + j * ldc] = be == 0.0 ? s : s + be * C[i + j * ldc];',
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
        # Load the C library and set OpenBLAS to one thread before the host builds its multiplet bases: those bases come
        # from null_space / eigh, and a degenerate subspace's basis depends on the BLAS threading.  Without this the
        # first engine of a process (built before the library) and later engines use different, equally valid bases,
        # so products of one vector across engines differ (seen at 36d: relative difference 0.82, energies equal).
        _lib()
        # pair-coupled bases on by default on the CPU (42b S=1: -24 % per product; checked on 12-24 sites, odd and even N);
        # SU2ED_PAIRB=0 turns them off, an explicit pair_basis argument wins
        if kwargs.get('pair_basis') is None:
            kwargs['pair_basis'] = ((0, 2), (1, 2)) if os.environ.get('SU2ED_PAIRB', '1') != '0' else ()
        super().__init__(*args, **kwargs)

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
        off = (A - self._ATbase[j]) // 8
        row, col = off // self._ATcols[j], off % self._ATcols[j]
        assert np.all(c['lda'][sel] == self._ATcols[j]), 'unexpected leading dimension'
        c['A'][sel] = self._ATptr[j] + (col * self._ATrows[j] + row) * 8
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
        return self._post(c)

    def _post(self, c):
        if self.transpose_a and c['n']:
            c = self._to_nn(c)
        if self.sort_gemms and c['n']:
            o = np.argsort(-(c['m'] * c['nn'] * c['k']), kind='stable')
            for key in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid'):
                c[key] = np.ascontiguousarray(c[key][o])
        return c

    small = 262144                       # GEMMs with m n k <= small use the inline kernel instead of the BLAS call
    variant = 2                          # inline kernel variant (see the C source); 2 measured fastest (job 4814570)
    sort_gemms = False                   # order the GEMMs of each call by decreasing m n k (set before the plan is built)

    by_output = False                    # stage 2 of each step as one call grouped by output block (else colour by colour)

    def _merge_stage2(self):
        """Per step, all stage-2 colours as one list sorted by output pointer, with segment starts (output-centric run)."""
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid')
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
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid')
        self.exe3 = []; self.fuse_stats = []
        for pair, c1, c2 in self.exe:
            if not c2:
                self.exe3.append((pair, c1, None)); continue
            s2 = {k_: np.concatenate([c[k_] for c in c2]) for k_ in keys}
            r0 = c1['C']; r1 = r0 + c1['m'] * c1['nn'] * 8         # T region of every stage-1 GEMM (ldc = m)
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
            tb = np.bincount(rank[c1id], weights=8.0 * c1['m'] * c1['nn'], minlength=len(labs))
            self.fuse_stats.append((len(labs), float(tb.max()), float(np.median(tb))))

    specialize = True                    # generate shape-specialised kernels for the plan's most frequent small dimensions
    spec_cover = 0.97                    # ... until they cover this share of the specialisable flops
    spec_max = 240                       # ... at most this many kernels
    spec_mk = 80                         # family 2: m, k constant and <= this (n at run time); 42b: m, k ~ 44-74
    spec_nk = 80                         # family 1: n <= this and k <= spec_mk constant (m at run time); columns in chunks of 12

    def _L(self):
        return _klib(getattr(self, '_kgen', ''))

    def _specialize(self):
        """Pick the (m, k) and (n, k) classes with most flops among the plan's NN GEMMs, generate one kernel per class
        with those dimensions as compile-time constants (family 2: C(:, j) for every column j from an A of m x k held in
        registers; family 1: rows of C in blocks of 8 with n accumulators in registers), compile them into this engine's
        library and set each GEMM's kernel id."""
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
        ids = {c_: i for i, c_ in enumerate(chosen)}
        for c in cs:
            sel_nn = (c['ta'] == 0) & (c['tb'] == 0)
            is2 = sel_nn & (c['m'] <= self.spec_mk) & (c['k'] <= self.spec_mk)
            is1 = sel_nn & ~is2 & (c['nn'] <= self.spec_nk) & (c['k'] <= self.spec_mk)
            kid = np.full(c['n'], -1, np.int32)
            for i in np.flatnonzero(is2 | is1):
                key = (2, int(c['m'][i]), int(c['k'][i])) if is2[i] else (1, int(c['nn'][i]), int(c['k'][i]))
                kid[i] = ids.get(key, -1)
            c['kid'] = kid
        self._kgen = _gen_kernels(chosen) if chosen else ''
        self.spec_stats = dict(kernels=len(chosen), flop_share=float(acc / fl.sum()), specialisable_share=float(tot / fl.sum()))

    tile_bytes = 262144                  # fused stage 2: output tiles of about this size take all their contributions in turn (0: off)

    rows_bytes = 0                       # fused tasks: stage-1 rows and the stage-2 columns they feed in tiles of about this size (0: off); measured 0.96x on 42b, 0.93x on 36d S=1 (jobs 4818748, 4818552), so off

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
                  & (mc1 > 0) & (t1['m'] % np.maximum(mc1, 1) == 0))
            g2 = (t2['ta'] == 0) & (t2['tb'] == 0) & (t2['ldb'] == t2['k'])
            good &= (np.minimum.reduceat(g1.astype(np.int8), s1) == 1) & (np.minimum.reduceat(g2.astype(np.int8), s2) == 1)
            mb1 = t1['m'] // np.maximum(mc1, 1)
            b1 = np.add.reduceat(8.0 * mb1 * (t1['nn'] + t1['k']), s1)               # T and X rows per ic
            b2 = np.add.reduceat(8.0 * t2['m'] * (t2['nn'] // np.maximum(mc2, 1)), s2)  # output columns per ic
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

    def _run_fused(self, t1, t2):
        keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid')
        if self.multi_out and 'gt' in t2:
            self._L().fused_multi(t1['ntask'], _p(t1['off']), _p(t2['gt']), *[_p(t1[k_]) for k_ in keys], *[_p(t2[k_]) for k_ in keys],
                                  _blas()[0], int(self.small), int(self.variant), int(self.tile_bytes), _p(t2['goff']), _p(t2['gmem']))
            return
        L = self._L(); L.set_rowt2(int(self.rowt2))
        L.fused(t1['ntask'], _p(t1['off']), _p(t2['off']), *[_p(t1[k_]) for k_ in keys], *[_p(t2[k_]) for k_ in keys],
                     _blas()[0], int(self.small), int(self.variant), int(self.tile_bytes), _p(t1['tmo']), _p(t1['tmc']),
                     _p(self._tile_widths(t1)))

    def _run_by_output(self, c):
        if c['nseg']:
            self._L().gemms_by_output(c['nseg'], _p(c['seg']), *[_p(c[k]) for k in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al',
                                   'be', 'A', 'B', 'C', 'kid')], _blas()[0], int(self.small), int(self.variant))

    def _run(self, c):
        if c['n']:
            self._L().gemms(c['n'], *[_p(c[k]) for k in ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid')],
                         _blas()[0], int(self.small), int(self.variant))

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
        _lib().relayout(_p(src), _p(dst), _p(self.boff), _p(self.bdims), _p(cb), _p(cs), len(cb),
                        perm[0], perm[1], perm[2], int(back), self.chunk)

    def zero(self, x):
        _lib().fill0(_p(x), x.size)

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
                y = np.empty(self.dim); accumulate = False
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
                d = self.host.q0_diag(); assert d is not None; self._dd = np.ascontiguousarray(d)
            t = clock(); _lib().diag_add(len(self._dd), _p(self.boff), _p(self.bdims), _p(self._dd), _p(x), _p(y)); lap('diag', t)
        return y

    def _mix(self, pair, v, back):
        """Pair-coupled basis changes in place (su2ed_gpu.SU2GPU._mix), C/OpenMP."""
        if pair not in self.pair_basis:
            return
        tb = self._mixtab[pair, 'out' if back else 'in']
        if tb['ntask']:
            _lib().mix(tb['ntask'], *[_p(tb[k_]) for k_ in ('tf', 'tp', 'tl', 'fn', 'fsib', 'fR', 'soff', 'Rp')], _p(v), int(back))

    def random(self, seed=7):
        v = np.empty(self.dim); self.zero(v)          # first touch by all threads: pages spread over the sockets
        rng = np.random.default_rng(seed)
        for s in range(0, self.dim, 1 << 24):
            e = min(self.dim, s + (1 << 24)); v[s:e] = rng.standard_normal(e - s)
        return v

    def lanczos2(self, tol=1e-12, maxit=600, seed=7, steps=None):
        """Two-vector Lanczos (as su2ed_dist.SU2Dist.lanczos2): u <- H v - beta u, the product accumulating into u."""
        L = _lib(); n = self.dim
        v = self.random(seed); u = np.empty(n); self.zero(u)
        L.scal(1.0 / math.sqrt(L.dot(_p(v), _p(v), n)), _p(v), n)
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        nit = steps if steps else maxit
        for it in range(nit):
            if b:
                L.scal(-b, _p(u), n)
            t = time.time(); self.matvec(v, u, accumulate=True); tmv += time.time() - t
            a = L.dot(_p(v), _p(u), n); L.axpby(-a, _p(v), 1.0, _p(u), n)
            al.append(a); b = math.sqrt(L.dot(_p(u), _p(u), n)); be.append(b)
            if not steps and it >= 3:
                e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv
                last = e
            L.scal(1.0 / b, _p(u), n)
            v, u = u, v
        e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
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
                          blas=os.path.basename(_blas()[2]), setup_s=round(setup, 2), first_product_s=round(first, 2), product_s=round(best, 4), gemms=int(gemms),
                          energy=float(e), steps=it, lanczos_s=round(tl, 2), product_s_in_lanczos=round(tmv, 2),
                          max_rss_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
