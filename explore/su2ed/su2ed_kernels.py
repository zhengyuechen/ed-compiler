#!/usr/bin/env python3
"""Custom CUDA kernels for su2ed_gpu:
1. Batched heterogeneous small-GEMM kernel (launch all small GEMMs in one call, zero alpha-splitting).
2. (Later) SM90 FP64 mma.sync Window-1 K-merge kernel.
"""
import os
import ctypes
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
