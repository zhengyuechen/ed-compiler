#!/usr/bin/env python3
"""Custom CUDA kernels for su2ed_gpu:
1. Batched heterogeneous small-GEMM / small-K-merge kernel (launch all small tasks in one call).
2. SM90 FP64 mma.sync.m16n8k16 Window-1 K-merge (Stage 2) and Stage-1 kernels via cp.async + stride=20.
"""
import os
import glob
import shutil
import ctypes
import hashlib
import subprocess
import tempfile
import numpy as np
import cupy as cp

_SMALL_GEMM_SRC = r'''
typedef long long i64;

template <typename T>
__device__ __forceinline__ void small_gemm_tile(
    int m, int n, int k, int lda, int ldb, int ldc, int ta,
    double alpha, double beta,
    const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
    int n0, double* __restrict__ As, double* __restrict__ Bs)
{
    // Block has 128 threads.
    // Load op(A) [m x k] into As[row * 32 + kk] (m <= 32, k <= 32).
    // Load B [k x n_len] into Bs[kk * 33 + col] (n_len <= 32).
    int tid = threadIdx.x;
    int n_len = n - n0;
    if (n_len > 32) n_len = 32;

    for (int idx = tid; idx < m * k; idx += 128) {
        int r = idx % m;
        int c = idx / m;
        double val = (ta == 0) ? (double)A[r + (i64)c * lda] : (double)A[c + (i64)r * lda];
        As[r * 32 + c] = alpha * val;
    }
    // Load B (k x n_len, col-major, ldb) coalesced along k
    for (int idx = tid; idx < k * n_len; idx += 128) {
        int kk = idx % k;
        int cc = idx / k;
        Bs[kk * 33 + cc] = (double)B[kk + (i64)(n0 + cc) * ldb];
    }
    __syncthreads();

    int col = tid & 31;       // 0..31 within n_tile
    int ty = tid >> 5;        // 0..3
    if (col < n_len) {
        double acc[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = 0.0;

        for (int kk = 0; kk < k; kk++) {
            double bval = Bs[kk * 33 + col];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int row = ty + (i << 2);
                if (row < m) acc[i] += As[row * 32 + kk] * bval;
            }
        }
        int gcol = n0 + col;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int row = ty + (i << 2);
            if (row < m) {
                i64 cidx = row + (i64)gcol * ldc;
                if (beta == 0.0) C[cidx] = (T)acc[i];
                else C[cidx] = (T)(beta * (double)C[cidx] + acc[i]);
            }
        }
    }
}

extern "C" __global__ void batched_small_gemm_f64(
    int ntasks,
    const int* __restrict__ task_gemm,
    const int* __restrict__ task_n0,
    const i64* __restrict__ PA,
    const i64* __restrict__ PB,
    const i64* __restrict__ PC,
    const int* __restrict__ gm,
    const int* __restrict__ gn,
    const int* __restrict__ gk,
    const int* __restrict__ glda,
    const int* __restrict__ gldb,
    const int* __restrict__ gldc,
    const int* __restrict__ gta,
    const double* __restrict__ gal,
    const double* __restrict__ gbe)
{
    int t = blockIdx.x;
    if (t >= ntasks) return;
    __shared__ double As[32 * 32];
    __shared__ double Bs[32 * 33];
    int g = task_gemm[t];
    small_gemm_tile<double>(
        gm[g], gn[g], gk[g], glda[g], gldb[g], gldc[g], gta[g],
        gal[g], gbe[g],
        (const double*)PA[g], (const double*)PB[g], (double*)PC[g],
        task_n0[t], As, Bs);
}

extern "C" __global__ void batched_small_gemm_f32(
    int ntasks,
    const int* __restrict__ task_gemm,
    const int* __restrict__ task_n0,
    const i64* __restrict__ PA,
    const i64* __restrict__ PB,
    const i64* __restrict__ PC,
    const int* __restrict__ gm,
    const int* __restrict__ gn,
    const int* __restrict__ gk,
    const int* __restrict__ glda,
    const int* __restrict__ gldb,
    const int* __restrict__ gldc,
    const int* __restrict__ gta,
    const double* __restrict__ gal,
    const double* __restrict__ gbe)
{
    int t = blockIdx.x;
    if (t >= ntasks) return;
    __shared__ double As[32 * 32];
    __shared__ double Bs[32 * 33];
    int g = task_gemm[t];
    small_gemm_tile<float>(
        gm[g], gn[g], gk[g], glda[g], gldb[g], gldc[g], gta[g],
        gal[g], gbe[g],
        (const float*)PA[g], (const float*)PB[g], (float*)PC[g],
        task_n0[t], As, Bs);
}
'''

_SMALL_MOD = {}


def _get_small_kernels():
    dev = cp.cuda.runtime.getDevice()
    if dev not in _SMALL_MOD:
        mod = cp.RawModule(code=_SMALL_GEMM_SRC, options=('--std=c++14',))
        _SMALL_MOD[dev] = (
            mod.get_function('batched_small_gemm_f64'),
            mod.get_function('batched_small_gemm_f32'),
        )
    return _SMALL_MOD[dev]


def build_small_gemm_plan(PA_np, PB_np, PC_np, m_np, n_np, k_np, lda_np, ldb_np, ldc_np, ta_np, al_np, be_np, fp32=False):
    """Build GPU SoA descriptor for small GEMMs (m <= 32 and k <= 32, tb == 0)."""
    ng = len(PA_np)
    if ng == 0:
        return None
    n_tiles = (n_np + 31) // 32
    task_gemm = np.repeat(np.arange(ng, dtype=np.int32), n_tiles)
    starts = np.repeat(np.cumsum(n_tiles) - n_tiles, n_tiles)
    task_n0 = ((np.arange(len(task_gemm), dtype=np.int32) - starts) * 32).astype(np.int32)
    return dict(
        ntasks=int(len(task_gemm)),
        fp32=bool(fp32),
        task_gemm=cp.asarray(task_gemm),
        task_n0=cp.asarray(task_n0),
        PA=cp.asarray(np.ascontiguousarray(PA_np, np.int64)),
        PB=cp.asarray(np.ascontiguousarray(PB_np, np.int64)),
        PC=cp.asarray(np.ascontiguousarray(PC_np, np.int64)),
        gm=cp.asarray(np.ascontiguousarray(m_np, np.int32)),
        gn=cp.asarray(np.ascontiguousarray(n_np, np.int32)),
        gk=cp.asarray(np.ascontiguousarray(k_np, np.int32)),
        glda=cp.asarray(np.ascontiguousarray(lda_np, np.int32)),
        gldb=cp.asarray(np.ascontiguousarray(ldb_np, np.int32)),
        gldc=cp.asarray(np.ascontiguousarray(ldc_np, np.int32)),
        gta=cp.asarray(np.ascontiguousarray(ta_np, np.int32)),
        gal=cp.asarray(np.ascontiguousarray(al_np, np.float64)),
        gbe=cp.asarray(np.ascontiguousarray(be_np, np.float64)),
    )


def run_small_gemms(plan):
    if plan is None or plan['ntasks'] == 0:
        return
    k64, k32 = _get_small_kernels()
    fn = k32 if plan['fp32'] else k64
    fn(
        (plan['ntasks'],), (128,),
        (
            np.int32(plan['ntasks']),
            plan['task_gemm'], plan['task_n0'],
            plan['PA'], plan['PB'], plan['PC'],
            plan['gm'], plan['gn'], plan['gk'],
            plan['glda'], plan['gldb'], plan['gldc'],
            plan['gta'], plan['gal'], plan['gbe'],
        ),
    )


_SM90_SRC = r'''
#include <cuda_runtime.h>
typedef long long i64;

#define SWZ(r, k) ((r) * 16 + ((k) ^ (((r) & 3) << 2)))

__device__ __forceinline__ void mma_m16n8k16_f64(
    double* d, const double* a, const double* b, const double* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, "
        "{%16, %17, %18, %19};\n"
        : "=d"(d[0]), "=d"(d[1]), "=d"(d[2]), "=d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]),
          "d"(a[4]), "d"(a[5]), "d"(a[6]), "d"(a[7]),
          "d"(b[0]), "d"(b[1]), "d"(b[2]), "d"(b[3]),
          "d"(c[0]), "d"(c[1]), "d"(c[2]), "d"(c[3])
    );
}

__device__ __forceinline__ void cp_async_8B(double* dst_smem, const double* src_gmem, bool pred) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.ca.shared.global [%0], [%1], 8;\n"
        "  @!p st.shared.b64 [%0], 0;\n"
        "}\n"
        :: "r"(smem_addr), "l"(src_gmem), "r"((int)pred)
    );
}

__device__ __forceinline__ void cp_async_8B_fast(double* dst_smem, const double* src_gmem) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n" ::); }

template <int WM>
__device__ __forceinline__ void load_kmerge_tile(
    double* __restrict__ As_buf, double* __restrict__ Bs_buf,
    const double* __restrict__ A, const double* __restrict__ B,
    int m, int n, int m0, int n0, int k0, int K, int lda, int ldb,
    bool full_mn, int tid)
{
    constexpr int THREADS = 64 * WM;
    if (full_mn && k0 + 16 <= K) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            cp_async_8B_fast(&As_buf[SWZ(rr, kk)], &A[(k0 + kk) + (i64)(m0 + rr) * lda]);
        }
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int rr = idx >> 4, kk = idx & 15;
            cp_async_8B_fast(&Bs_buf[SWZ(rr, kk)], &B[(k0 + kk) + (i64)(n0 + rr) * ldb]);
        }
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            int gr = m0 + rr, gk = k0 + kk;
            bool pa = (gr < m && gk < K);
            cp_async_8B(&As_buf[SWZ(rr, kk)], pa ? &A[gk + (i64)gr * lda] : A, pa);
        }
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int rr = idx >> 4, kk = idx & 15;
            int gc = n0 + rr, gk = k0 + kk;
            bool pb = (gc < n && gk < K);
            cp_async_8B(&Bs_buf[SWZ(rr, kk)], pb ? &B[gk + (i64)gc * ldb] : B, pb);
        }
    }
}

// Stage-2 Window-1 K-merge SM90 MMA kernel (BM = 16*WM x 64 x 16, 64*WM threads, XOR-swizzled stride-16)
template <int WM>
__device__ __forceinline__ void kmerge_wm_impl(
    int ntiles,
    const int* __restrict__ tile_task,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_n0,
    const int* __restrict__ tm,
    const int* __restrict__ tn,
    const int* __restrict__ tldc,
    const int* __restrict__ tsp_start,
    const int* __restrict__ tsp_end,
    const double* __restrict__ tbeta,
    const i64* __restrict__ tPC,
    const i64* __restrict__ sPA,
    const i64* __restrict__ sPB,
    const int* __restrict__ sk,
    const int* __restrict__ slda,
    const int* __restrict__ sldb,
    const double* __restrict__ sal)
{
    constexpr int BM = 16 * WM;
    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], ldc = tldc[task];
    int m0 = tile_m0[tile], n0 = tile_n0[tile];
    int sp0 = tsp_start[task], sp1 = tsp_end[task];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int mw = warp >> 1;      // 0..WM-1
    int nw = warp & 1;       // 0..1
    int g = lane >> 2;       // 0..7
    int t = lane & 3;        // 0..3

    __shared__ double As[2][BM * 16];
    __shared__ double Bs[2][64 * 16];

    double acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    if (sp0 < sp1) {
        int sp = sp0;
        const double* A_cur = (const double*)sPA[sp];
        const double* B_cur = (const double*)sPB[sp];
        int K_cur = sk[sp], lda_cur = slda[sp], ldb_cur = sldb[sp];
        double al_cur = sal[sp];
        int k0 = 0, buf = 0;
        bool full_mn = (m0 + BM <= m && n0 + 64 <= n);

        load_kmerge_tile<WM>(As[0], Bs[0], A_cur, B_cur, m, n, m0, n0, 0, K_cur, lda_cur, ldb_cur, full_mn, tid);
        cp_async_commit();

        while (true) {
            int next_k0 = k0 + 16;
            int next_sp = sp;
            const double* A_next = A_cur;
            const double* B_next = B_cur;
            int K_next = K_cur, lda_next = lda_cur, ldb_next = ldb_cur;
            double al_next = al_cur;
            if (next_k0 >= K_cur) {
                next_sp = sp + 1;
                next_k0 = 0;
                if (next_sp < sp1) {
                    A_next = (const double*)sPA[next_sp];
                    B_next = (const double*)sPB[next_sp];
                    K_next = sk[next_sp];
                    lda_next = slda[next_sp];
                    ldb_next = sldb[next_sp];
                    al_next = sal[next_sp];
                }
            }
            bool has_next = (next_sp < sp1);
            if (has_next) {
                int nb = buf ^ 1;
                load_kmerge_tile<WM>(As[nb], Bs[nb], A_next, B_next, m, n, m0, n0, next_k0, K_next, lda_next, ldb_next, full_mn, tid);
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();

            int rb = mw * 16;
            double a[8];
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                a[2 * p]     = al_cur * As[buf][SWZ(rb + g, t + 4 * p)];
                a[2 * p + 1] = al_cur * As[buf][SWZ(rb + g + 8, t + 4 * p)];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int cb = nw * 32 + ni * 8;
                double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bs[buf][SWZ(cb + g, t + 4 * p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            __syncthreads();
            if (!has_next) break;
            buf ^= 1;
            sp = next_sp; k0 = next_k0;
            A_cur = A_next; B_cur = B_next; K_cur = K_next; lda_cur = lda_next; ldb_cur = ldb_next; al_cur = al_next;
        }
    }

    double* C = (double*)tPC[task];
    double beta = tbeta[task];
    int row_base = m0 + mw * 16;
    int r0 = row_base + g, r1 = row_base + g + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int col_base = n0 + nw * 32 + ni * 8;
        int c0 = col_base + 2 * t, c1 = col_base + 2 * t + 1;
        if (c0 < n) {
            if (r0 < m) C[r0 + (i64)c0 * ldc] = (beta == 0.0) ? acc[ni][0] : (beta * C[r0 + (i64)c0 * ldc] + acc[ni][0]);
            if (r1 < m) C[r1 + (i64)c0 * ldc] = (beta == 0.0) ? acc[ni][2] : (beta * C[r1 + (i64)c0 * ldc] + acc[ni][2]);
        }
        if (c1 < n) {
            if (r0 < m) C[r0 + (i64)c1 * ldc] = (beta == 0.0) ? acc[ni][1] : (beta * C[r0 + (i64)c1 * ldc] + acc[ni][1]);
            if (r1 < m) C[r1 + (i64)c1 * ldc] = (beta == 0.0) ? acc[ni][3] : (beta * C[r1 + (i64)c1 * ldc] + acc[ni][3]);
        }
    }
}

#define DEF_KMERGE(WM, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void kmerge_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tldc, \
    const int* __restrict__ tsp_start, const int* __restrict__ tsp_end, const double* __restrict__ tbeta, \
    const i64* __restrict__ tPC, const i64* __restrict__ sPA, const i64* __restrict__ sPB, \
    const int* __restrict__ sk, const int* __restrict__ slda, const int* __restrict__ sldb, const double* __restrict__ sal) \
{ kmerge_wm_impl<WM>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tldc, tsp_start, tsp_end, tbeta, tPC, sPA, sPB, sk, slda, sldb, sal); }

DEF_KMERGE(2, 128, 2)
DEF_KMERGE(3, 192, 2)
DEF_KMERGE(4, 256, 2)
DEF_KMERGE(5, 320, 1)

// Small K-merge kernel for tiny m <= 16 tasks (128 threads, 32 cols/tile)
extern "C" __global__ void kmerge_small_f64(
    int ntiles,
    const int* __restrict__ tile_task,
    const int* __restrict__ tile_n0,
    const int* __restrict__ tm,
    const int* __restrict__ tn,
    const int* __restrict__ tldc,
    const int* __restrict__ tsp_start,
    const int* __restrict__ tsp_end,
    const double* __restrict__ tbeta,
    const i64* __restrict__ tPC,
    const i64* __restrict__ sPA,
    const i64* __restrict__ sPB,
    const int* __restrict__ sk,
    const int* __restrict__ slda,
    const int* __restrict__ sldb,
    const double* __restrict__ sal)
{
    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], ldc = tldc[task];
    int n0 = tile_n0[tile];
    int n_len = n - n0;
    if (n_len > 32) n_len = 32;
    int sp0 = tsp_start[task], sp1 = tsp_end[task];

    __shared__ double As[16 * 32];
    __shared__ double Bs[32 * 33];

    int tid = threadIdx.x;
    int col = tid & 31;
    int ty = tid >> 5;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};

    for (int sp = sp0; sp < sp1; sp++) {
        const double* A = (const double*)sPA[sp];
        const double* B = (const double*)sPB[sp];
        int K = sk[sp], lda = slda[sp], ldb = sldb[sp];
        double al = sal[sp];

        for (int k0 = 0; k0 < K; k0 += 32) {
            int klen = K - k0;
            if (klen > 32) klen = 32;
            for (int idx = tid; idx < m * klen; idx += 128) {
                int r = idx % m;
                int kk = idx / m;
                As[r * 32 + kk] = al * A[(k0 + kk) + (i64)r * lda];
            }
            for (int idx = tid; idx < klen * n_len; idx += 128) {
                int kk = idx % klen;
                int cc = idx / klen;
                Bs[kk * 33 + cc] = B[(k0 + kk) + (i64)(n0 + cc) * ldb];
            }
            __syncthreads();
            if (col < n_len) {
                for (int kk = 0; kk < klen; kk++) {
                    double bv = Bs[kk * 33 + col];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int row = ty + (i << 2);
                        if (row < m) acc[i] += As[row * 32 + kk] * bv;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (col < n_len) {
        double* C = (double*)tPC[task];
        double beta = tbeta[task];
        int gcol = n0 + col;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = ty + (i << 2);
            if (row < m) {
                i64 cidx = row + (i64)gcol * ldc;
                C[cidx] = (beta == 0.0) ? acc[i] : (beta * C[cidx] + acc[i]);
            }
        }
    }
}

template <int WM>
__device__ __forceinline__ void load_stage1_tile(
    double* __restrict__ As_buf, double* __restrict__ Bs_buf,
    const double* __restrict__ A, const double* __restrict__ B,
    int m, int n, int m0, int n0, int k0, int K, int lda, int ldb,
    bool full_mn, int tid)
{
    constexpr int THREADS = 64 * WM;
    if (full_mn && k0 + 16 <= K) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            cp_async_8B_fast(&As_buf[SWZ(rr, kk)], &A[(i64)(m0 + rr) * lda + (k0 + kk)]);
        }
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int k_b = idx >> 6, c_b = idx & 63;
            cp_async_8B_fast(&Bs_buf[SWZ(c_b, k_b)], &B[(i64)(k0 + k_b) * ldb + (n0 + c_b)]);
        }
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            int gr = m0 + rr, gk = k0 + kk;
            bool pa = (gr < m && gk < K);
            cp_async_8B(&As_buf[SWZ(rr, kk)], pa ? &A[(i64)gr * lda + gk] : A, pa);
        }
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += THREADS) {
            int k_b = idx >> 6, c_b = idx & 63;
            int gc = n0 + c_b, gkb = k0 + k_b;
            bool pb = (gkb < K && gc < n);
            cp_async_8B(&Bs_buf[SWZ(c_b, k_b)], pb ? &B[(i64)gkb * ldb + gc] : B, pb);
        }
    }
}

// Stage-1 SM90 MMA kernel via transpose identity: T (M x N, row-major) = A (M x K, row-major) @ X (K x N, row-major)
template <int WM>
__device__ __forceinline__ void stage1_wm_impl(
    int ntiles,
    const int* __restrict__ tile_task,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_n0,
    const int* __restrict__ tm,
    const int* __restrict__ tn,
    const int* __restrict__ tk,
    const int* __restrict__ tlda,
    const int* __restrict__ tldb,
    const int* __restrict__ tldc,
    const i64* __restrict__ tPA,
    const i64* __restrict__ tPB,
    const i64* __restrict__ tPC)
{
    constexpr int BM = 16 * WM;
    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], K = tk[task];
    int lda = tlda[task], ldb = tldb[task], ldc = tldc[task];
    int m0 = tile_m0[tile], n0 = tile_n0[tile];
    const double* A = (const double*)tPA[task];
    const double* B = (const double*)tPB[task];
    double* C = (double*)tPC[task];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int mw = warp >> 1;
    int nw = warp & 1;
    int g = lane >> 2;
    int t = lane & 3;

    __shared__ double As[2][BM * 16];
    __shared__ double Bs[2][64 * 16];

    double acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    if (K > 0) {
        int buf = 0;
        bool full_mn = (m0 + BM <= m && n0 + 64 <= n);
        load_stage1_tile<WM>(As[0], Bs[0], A, B, m, n, m0, n0, 0, K, lda, ldb, full_mn, tid);
        cp_async_commit();

        for (int k0 = 0; k0 < K; k0 += 16) {
            int k_next = k0 + 16;
            bool has_next = (k_next < K);
            if (has_next) {
                int nb = buf ^ 1;
                load_stage1_tile<WM>(As[nb], Bs[nb], A, B, m, n, m0, n0, k_next, K, lda, ldb, full_mn, tid);
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();

            int rb = mw * 16;
            double a[8];
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                a[2 * p]     = As[buf][SWZ(rb + g, t + 4 * p)];
                a[2 * p + 1] = As[buf][SWZ(rb + g + 8, t + 4 * p)];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int cb = nw * 32 + ni * 8;
                double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bs[buf][SWZ(cb + g, t + 4 * p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            buf ^= 1;
            __syncthreads();
        }
    }

    int row_base = m0 + mw * 16;
    int r0 = row_base + g, r1 = row_base + g + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int col_base = n0 + nw * 32 + ni * 8;
        int c0 = col_base + 2 * t, c1 = col_base + 2 * t + 1;
        if (r0 < m) {
            if (c0 < n) C[(i64)r0 * ldc + c0] = acc[ni][0];
            if (c1 < n) C[(i64)r0 * ldc + c1] = acc[ni][1];
        }
        if (r1 < m) {
            if (c0 < n) C[(i64)r1 * ldc + c0] = acc[ni][2];
            if (c1 < n) C[(i64)r1 * ldc + c1] = acc[ni][3];
        }
    }
}

#define DEF_STAGE1(WM, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void stage1_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk, \
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc, \
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC) \
{ stage1_wm_impl<WM>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tk, tlda, tldb, tldc, tPA, tPB, tPC); }

DEF_STAGE1(2, 128, 2)
DEF_STAGE1(3, 192, 2)
DEF_STAGE1(4, 256, 2)
DEF_STAGE1(5, 320, 1)
'''

_SM90_MOD = {}
_WMS = (2, 3, 4, 5)


def _find_nvcc():
    for cand in (
        os.environ.get('SU2ED_NVCC'),
        shutil.which('nvcc'),
        os.path.join(os.environ['CUDA_HOME'], 'bin', 'nvcc') if os.environ.get('CUDA_HOME') else None,
        os.path.join(os.environ['CUDA_PATH'], 'bin', 'nvcc') if os.environ.get('CUDA_PATH') else None,
        '/usr/local/cuda/bin/nvcc',
        *sorted(glob.glob('/usr/local/cuda-*/bin/nvcc'), reverse=True),
    ):
        if cand and os.path.exists(cand):
            return cand
    return None


def sm90_available():
    if cp is None:
        return False
    try:
        cc = cp.cuda.Device().compute_capability
        if int(cc) != 90:
            return False
    except Exception:
        return False
    return _find_nvcc() is not None


def _get_sm90_kernels():
    dev = cp.cuda.runtime.getDevice()
    if dev not in _SM90_MOD:
        nvcc_path = _find_nvcc()
        if nvcc_path is None:
            raise RuntimeError('nvcc not found for sm_90 kernel compilation')
        cache_dir = os.environ.get('CUPY_CACHE_DIR') or os.environ.get('EDC_CACHE') or os.path.expanduser('~/.cache/su2ed_kernels')
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha256(_SM90_SRC.encode('utf-8')).hexdigest()[:16]
        cubin_path = os.path.join(cache_dir, f'sm90_su2ed_{h}.cubin')
        if not os.path.exists(cubin_path):
            with tempfile.TemporaryDirectory(dir=cache_dir) as td:
                cu = os.path.join(td, 'k.cu')
                tmp_cubin = os.path.join(td, 'k.cubin')
                with open(cu, 'w') as f:
                    f.write(_SM90_SRC)
                r = subprocess.run(
                    [nvcc_path, '-arch=sm_90', '--cubin', '-O3', cu, '-o', tmp_cubin],
                    capture_output=True, text=True,
                )
                if r.returncode != 0:
                    raise RuntimeError(f'nvcc sm_90 failed: {r.stderr}')
                os.replace(tmp_cubin, cubin_path)
        mod = cp.RawModule(path=cubin_path)
        _SM90_MOD[dev] = (
            {16 * wm: mod.get_function(f'kmerge_w{wm}') for wm in _WMS},
            mod.get_function('kmerge_small_f64'),
            {16 * wm: mod.get_function(f'stage1_w{wm}') for wm in _WMS},
        )
    return _SM90_MOD[dev]


def _pick_bm(M_arr):
    """Choose BM in (32, 48, 64, 80) minimizing padded rows; ties broken by largest BM."""
    best_pad = np.full(len(M_arr), np.iinfo(np.int64).max, dtype=np.int64)
    best_bm = np.full(len(M_arr), 80, dtype=np.int32)
    M64 = M_arr.astype(np.int64)
    for bm in (80, 64, 48, 32):
        pad = ((M64 + bm - 1) // bm) * bm
        better = pad < best_pad
        best_pad = np.where(better, pad, best_pad)
        best_bm = np.where(better, bm, best_bm)
    return best_bm


def build_kmerge_plan(mbo_arr, n_arr, kk_arr, ld_arr, al_arr, A_arr, B_arr, C_arr, seen_C=None, first_beta0=False):
    """Build Stage-2 Window-1 K-merge plan grouping all GEMMs by output C pointer."""
    ng = len(C_arr)
    if ng == 0:
        return None
    assert np.all(kk_arr > 0)
    o = np.argsort(C_arr, kind='stable')
    Cs = C_arr[o]
    is_new = np.r_[True, Cs[1:] != Cs[:-1]]
    st = np.flatnonzero(is_new)
    en = np.r_[st[1:], ng]

    ntasks = len(st)
    tm = mbo_arr[o[st]].astype(np.int32)
    tn = n_arr[o[st]].astype(np.int32)
    assert np.all(mbo_arr[o] == np.repeat(tm, en - st)) and np.all(n_arr[o] == np.repeat(tn, en - st))
    tPC = Cs[st].astype(np.int64)
    if first_beta0 and seen_C is not None:
        tbeta = np.ones(ntasks, dtype=np.float64)
        for idx_t, pc_v in enumerate(tPC.tolist()):
            if pc_v not in seen_C:
                seen_C.add(pc_v)
                tbeta[idx_t] = 0.0
    else:
        tbeta = np.ones(ntasks, dtype=np.float64)

    sk = kk_arr[o].astype(np.int32)
    ktot = np.add.reduceat(sk.astype(np.int64), st)
    small_mask = (tm <= 16) & ((tm.astype(np.int64) * tn * ktot) <= 32768)

    def make_tiles(task_ids, tile_m, tile_n):
        if len(task_ids) == 0:
            return None
        ms = tm[task_ids]
        ns = tn[task_ids]
        nm = (ms + tile_m - 1) // tile_m if tile_m > 0 else np.ones_like(ms)
        nn = (ns + tile_n - 1) // tile_n
        tot_t = nm * nn
        t_task = np.repeat(task_ids.astype(np.int32), tot_t)
        starts = np.repeat(np.cumsum(tot_t) - tot_t, tot_t)
        local = np.arange(len(t_task), dtype=np.int32) - starts
        nn_rep = np.repeat(nn, tot_t)
        t_m0 = ((local // nn_rep) * tile_m).astype(np.int32) if tile_m > 0 else None
        t_n0 = ((local % nn_rep) * tile_n).astype(np.int32)
        return (int(len(t_task)), cp.asarray(t_task), cp.asarray(t_m0) if t_m0 is not None else None, cp.asarray(t_n0))

    small_ids = np.flatnonzero(small_mask)
    mma_ids = np.flatnonzero(~small_mask)
    mma_buckets = {}
    if len(mma_ids):
        bms = _pick_bm(tm[mma_ids])
        for bm in (32, 48, 64, 80):
            sub = mma_ids[bms == bm]
            if len(sub):
                mma_buckets[bm] = make_tiles(sub, bm, 64)

    tm_gpu = cp.asarray(tm)
    sk_gpu = cp.asarray(sk)

    return dict(
        small_tiles=make_tiles(small_ids, 0, 32),
        mma_buckets=mma_buckets,
        tm=tm_gpu, tn=cp.asarray(tn), tldc=tm_gpu,
        tsp_start=cp.asarray(st.astype(np.int32)), tsp_end=cp.asarray(en.astype(np.int32)),
        tbeta=cp.asarray(tbeta), tPC=cp.asarray(tPC),
        sPA=cp.asarray(np.ascontiguousarray(A_arr[o], np.int64)),
        sPB=cp.asarray(np.ascontiguousarray(B_arr[o], np.int64)),
        sk=sk_gpu,
        slda=cp.asarray(np.ascontiguousarray(ld_arr[o], np.int32)),
        sldb=sk_gpu,
        sal=cp.asarray(np.ascontiguousarray(al_arr[o], np.float64)),
    )


def run_kmerge(plan):
    if plan is None:
        return
    k_mma_map, k_small, _ = _get_sm90_kernels()
    if plan['small_tiles'] is not None:
        nt, tt, _, tn0 = plan['small_tiles']
        k_small((nt,), (128,), (
            np.int32(nt), tt, tn0,
            plan['tm'], plan['tn'], plan['tldc'], plan['tsp_start'], plan['tsp_end'], plan['tbeta'], plan['tPC'],
            plan['sPA'], plan['sPB'], plan['sk'], plan['slda'], plan['sldb'], plan['sal'],
        ))
    for bm, (nt, tt, tm0, tn0) in plan['mma_buckets'].items():
        k_mma_map[bm]((nt,), (4 * bm,), (
            np.int32(nt), tt, tm0, tn0,
            plan['tm'], plan['tn'], plan['tldc'], plan['tsp_start'], plan['tsp_end'], plan['tbeta'], plan['tPC'],
            plan['sPA'], plan['sPB'], plan['sk'], plan['slda'], plan['sldb'], plan['sal'],
        ))


def build_stage1_mma_plan(m_arr, n_arr, k_arr, lda_arr, ldb_arr, ldc_arr, A_arr, B_arr, C_arr):
    """Build Stage-1 SM90 MMA plan via transpose: T(n x m) = B^T(n x k, row-maj) @ A^T(k x m, row-maj)."""
    ng = len(A_arr)
    if ng == 0:
        return None
    M_arr = n_arr.astype(np.int32)
    N_arr = m_arr.astype(np.int32)
    K_arr = k_arr.astype(np.int32)
    small_mask = (m_arr <= 32) & (k_arr <= 32) & ((m_arr.astype(np.int64) * n_arr * k_arr) <= 32768)

    small_plan = None
    if small_mask.any():
        small_plan = build_small_gemm_plan(
            A_arr[small_mask], B_arr[small_mask], C_arr[small_mask],
            m_arr[small_mask], n_arr[small_mask], k_arr[small_mask],
            lda_arr[small_mask], ldb_arr[small_mask], ldc_arr[small_mask],
            np.zeros(int(small_mask.sum()), np.int32),
            np.ones(int(small_mask.sum()), np.float64),
            np.zeros(int(small_mask.sum()), np.float64),
            fp32=False,
        )

    mma_plan = None
    mma_ids = np.flatnonzero(~small_mask)
    if len(mma_ids):
        ms = M_arr[mma_ids]; ns = N_arr[mma_ids]; ks = K_arr[mma_ids]
        bms = _pick_bm(ms)
        buckets = {}
        for bm in (32, 48, 64, 80):
            sel = np.flatnonzero(bms == bm)
            if not len(sel):
                continue
            nm = (ms[sel] + bm - 1) // bm; nn = (ns[sel] + 63) // 64
            tot_t = nm * nn
            t_task = np.repeat(sel.astype(np.int32), tot_t)
            starts = np.repeat(np.cumsum(tot_t) - tot_t, tot_t)
            local = np.arange(len(t_task), dtype=np.int32) - starts
            nn_rep = np.repeat(nn, tot_t)
            t_m0 = ((local // nn_rep) * bm).astype(np.int32)
            t_n0 = ((local % nn_rep) * 64).astype(np.int32)
            buckets[bm] = (int(len(t_task)), cp.asarray(t_task), cp.asarray(t_m0), cp.asarray(t_n0))
        ns_gpu = cp.asarray(ns)
        mma_plan = dict(
            buckets=buckets,
            tm=cp.asarray(ms), tn=ns_gpu, tk=cp.asarray(ks),
            tlda=cp.asarray(ldb_arr[mma_ids].astype(np.int32)),
            tldb=ns_gpu, tldc=ns_gpu,
            tPA=cp.asarray(np.ascontiguousarray(B_arr[mma_ids], np.int64)),
            tPB=cp.asarray(np.ascontiguousarray(A_arr[mma_ids], np.int64)),
            tPC=cp.asarray(np.ascontiguousarray(C_arr[mma_ids], np.int64)),
        )
    return dict(small=small_plan, mma=mma_plan)


def run_stage1_mma(plan):
    if plan is None:
        return
    if plan['small'] is not None:
        run_small_gemms(plan['small'])
    mp = plan['mma']
    if mp is not None:
        _, _, k_s1_map = _get_sm90_kernels()
        for bm, (nt, tt, tm0, tn0) in mp['buckets'].items():
            k_s1_map[bm]((nt,), (4 * bm,), (
                np.int32(nt), tt, tm0, tn0,
                mp['tm'], mp['tn'], mp['tk'], mp['tlda'], mp['tldb'], mp['tldc'],
                mp['tPA'], mp['tPB'], mp['tPC'],
            ))
