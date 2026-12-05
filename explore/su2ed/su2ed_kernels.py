#!/usr/bin/env python3
"""Custom CUDA kernels for su2ed_gpu:
1. Batched heterogeneous small-GEMM / small-K-merge kernel (launch all small tasks in one call).
2. SM90 FP64 mma.sync.m16n8k16 Window-1 K-merge (Stage 2) and Stage-1 kernels via cp.async + XOR swizzle,
   with cached per-shape empirical tile auto-tuning (BN=64 2-stage vs BN=128 3/4-stage) and optional
   host-staged GPU plans for low-VRAM mode.
"""
import os
import glob
import json
import shutil
import hashlib
import subprocess
import tempfile
import threading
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
_STAGE_BUF = {}
_STAGE_INFLIGHT = {}


def _is_host_staged():
    v = os.environ.get('SU2ED_HOST_PLANS')
    if v is not None:
        return v != '0'
    return os.environ.get('SU2ED_MEM_MODE', 'fast').lower() == 'low' or os.environ.get('SU2ED_LOW_MEM', '0') != '0'


def _pack_host_arrays(arrs):
    """Pack a list of numpy arrays into one 256-byte-aligned uint8 pinned host blob + specs + pinned handle."""
    specs = []
    off = 0
    contig = []
    for a in arrs:
        a = np.ascontiguousarray(a)
        off = (off + 255) & ~255
        specs.append((off, a.dtype, a.shape, a.nbytes))
        off += a.nbytes
        contig.append(a)
    nbytes = max(off, 1)
    pmem = None
    if cp is not None:
        try:
            pmem = cp.cuda.alloc_pinned_memory(nbytes)
            blob = np.frombuffer(memoryview(pmem), dtype=np.uint8, count=nbytes)
        except Exception:
            pmem = None
            blob = np.empty(nbytes, dtype=np.uint8)
    else:
        blob = np.empty(nbytes, dtype=np.uint8)
    for a, (o, _, _, nb) in zip(contig, specs):
        if nb > 0:
            blob[o:o + nb] = np.frombuffer(a.data, dtype=np.uint8, count=nb)
    return blob, specs, pmem


def _stage_to_device(blob, specs, pmem=None):
    """Copy a packed host blob into a per-(device, thread, stream) GPU staging buffer and return CuPy views."""
    dev = cp.cuda.runtime.getDevice()
    stream = cp.cuda.get_current_stream()
    key = (dev, threading.get_ident(), int(stream.ptr))
    nb = int(blob.nbytes)
    buf = _STAGE_BUF.get(key)
    if buf is None or buf.nbytes < nb:
        buf = cp.empty(max(nb, 256), dtype=cp.uint8)
        _STAGE_BUF[key] = buf
    if pmem is not None and nb > 0:
        cp.cuda.runtime.memcpyAsync(
            int(buf.data.ptr), int(pmem.ptr), nb,
            cp.cuda.runtime.memcpyHostToDevice, int(stream.ptr),
        )
        ev = cp.cuda.Event()
        ev.record(stream)
        q = _STAGE_INFLIGHT.setdefault(key, [])
        q[:] = [(e, p) for (e, p) in q if not e.done]
        q.append((ev, pmem))
    else:
        buf[:nb].set(blob)
    return [cp.ndarray(shape, dtype=dt, memptr=buf.data + off) for off, dt, shape, _ in specs]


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
    arrs = [
        task_gemm, task_n0,
        np.ascontiguousarray(PA_np, np.int64), np.ascontiguousarray(PB_np, np.int64), np.ascontiguousarray(PC_np, np.int64),
        np.ascontiguousarray(m_np, np.int32), np.ascontiguousarray(n_np, np.int32), np.ascontiguousarray(k_np, np.int32),
        np.ascontiguousarray(lda_np, np.int32), np.ascontiguousarray(ldb_np, np.int32), np.ascontiguousarray(ldc_np, np.int32),
        np.ascontiguousarray(ta_np, np.int32), np.ascontiguousarray(al_np, np.float64), np.ascontiguousarray(be_np, np.float64),
    ]
    nt = int(len(task_gemm))
    if _is_host_staged():
        blob, specs, pmem = _pack_host_arrays(arrs)
        return dict(ntasks=nt, fp32=bool(fp32), host_staged=True, blob=blob, specs=specs, pmem=pmem)
    names = ('task_gemm', 'task_n0', 'PA', 'PB', 'PC', 'gm', 'gn', 'gk', 'glda', 'gldb', 'gldc', 'gta', 'gal', 'gbe')
    d = dict(ntasks=nt, fp32=bool(fp32), host_staged=False)
    for nm, a in zip(names, arrs):
        d[nm] = cp.asarray(a)
    return d


def run_small_gemms(plan):
    if plan is None or plan['ntasks'] == 0:
        return
    k64, k32 = _get_small_kernels()
    fn = k32 if plan['fp32'] else k64
    if plan.get('host_staged'):
        args = _stage_to_device(plan['blob'], plan['specs'], plan.get('pmem'))
    else:
        args = [plan[nm] for nm in ('task_gemm', 'task_n0', 'PA', 'PB', 'PC', 'gm', 'gn', 'gk', 'glda', 'gldb', 'gldc', 'gta', 'gal', 'gbe')]
    fn((plan['ntasks'],), (128,), (np.int32(plan['ntasks']), *args))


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
template <int N> __device__ __forceinline__ void cp_async_wait();
template <> __device__ __forceinline__ void cp_async_wait<0>() { asm volatile("cp.async.wait_group 0;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<1>() { asm volatile("cp.async.wait_group 1;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<2>() { asm volatile("cp.async.wait_group 2;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<3>() { asm volatile("cp.async.wait_group 3;\n" ::); }

template <int WM>
__device__ __forceinline__ void load_kmerge_b64(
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

// Exact V2 Stage-2 Window-1 K-merge SM90 MMA kernel (BM = 16*WM x 64 x 16, static 2-stage smem)
template <int WM>
__device__ __forceinline__ void kmerge_b64_impl(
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

        load_kmerge_b64<WM>(As[0], Bs[0], A_cur, B_cur, m, n, m0, n0, 0, K_cur, lda_cur, ldb_cur, full_mn, tid);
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
                load_kmerge_b64<WM>(As[nb], Bs[nb], A_next, B_next, m, n, m0, n0, next_k0, K_next, lda_next, ldb_next, full_mn, tid);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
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

#define DEF_KMERGE_B64(WM, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void kmerge_b64_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tldc, \
    const int* __restrict__ tsp_start, const int* __restrict__ tsp_end, const double* __restrict__ tbeta, \
    const i64* __restrict__ tPC, const i64* __restrict__ sPA, const i64* __restrict__ sPB, \
    const int* __restrict__ sk, const int* __restrict__ slda, const int* __restrict__ sldb, const double* __restrict__ sal) \
{ kmerge_b64_impl<WM>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tldc, tsp_start, tsp_end, tbeta, tPC, sPA, sPB, sk, slda, sldb, sal); }

DEF_KMERGE_B64(2, 128, 2)
DEF_KMERGE_B64(3, 192, 2)
DEF_KMERGE_B64(4, 256, 2)
DEF_KMERGE_B64(5, 320, 1)

template <int WM, int BN>
__device__ __forceinline__ void load_kmerge_tile(
    double* __restrict__ As_buf, double* __restrict__ Bs_buf,
    const double* __restrict__ A, const double* __restrict__ B,
    int m, int n, int m0, int n0, int k0, int K, int lda, int ldb,
    bool full_mn, int tid)
{
    constexpr int THREADS = 64 * WM;
    constexpr int B_ELEMS = BN * 16;
    if (full_mn && k0 + 16 <= K) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            cp_async_8B_fast(&As_buf[SWZ(rr, kk)], &A[(k0 + kk) + (i64)(m0 + rr) * lda]);
        }
        #pragma unroll
        for (int idx = tid; idx < B_ELEMS; idx += THREADS) {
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
        for (int idx = tid; idx < B_ELEMS; idx += THREADS) {
            int rr = idx >> 4, kk = idx & 15;
            int gc = n0 + rr, gk = k0 + kk;
            bool pb = (gc < n && gk < K);
            cp_async_8B(&Bs_buf[SWZ(rr, kk)], pb ? &B[gk + (i64)gc * ldb] : B, pb);
        }
    }
}

// Stage-2 Window-1 K-merge SM90 MMA kernel (BM = 16*WM x BN x 16, STAGES cp.async, XOR-swizzled)
template <int WM, int BN, int STAGES>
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
    constexpr int A_STR = BM * 16;
    constexpr int B_STR = BN * 16;
    constexpr int N_ITERS = BN / 16;
    constexpr int NW_COLS = BN / 2;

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

    extern __shared__ double smem[];
    double* As = smem;
    double* Bs = smem + STAGES * A_STR;

    double acc[N_ITERS][4];
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    if (sp0 < sp1) {
        int sp_ld = sp0, k0_ld = 0;
        const double* A_ld = (const double*)sPA[sp_ld];
        const double* B_ld = (const double*)sPB[sp_ld];
        int K_ld = sk[sp_ld], lda_ld = slda[sp_ld], ldb_ld = sldb[sp_ld];
        bool full_mn = (m0 + BM <= m && n0 + BN <= n);

        auto adv_ld = [&]() {
            k0_ld += 16;
            if (k0_ld >= K_ld) {
                sp_ld++;
                k0_ld = 0;
                if (sp_ld < sp1) {
                    A_ld = (const double*)sPA[sp_ld];
                    B_ld = (const double*)sPB[sp_ld];
                    K_ld = sk[sp_ld]; lda_ld = slda[sp_ld]; ldb_ld = sldb[sp_ld];
                }
            }
        };

        int wr = 0;
        #pragma unroll
        for (int s = 0; s < STAGES - 1; s++) {
            if (sp_ld < sp1) {
                load_kmerge_tile<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A_ld, B_ld, m, n, m0, n0, k0_ld, K_ld, lda_ld, ldb_ld, full_mn, tid);
                cp_async_commit();
                wr = (wr + 1) % STAGES;
                adv_ld();
            }
        }

        int sp = sp0, k0 = 0, K_cur = sk[sp0];
        double al_cur = sal[sp0];
        int rd = 0;
        while (sp < sp1) {
            if (sp_ld < sp1) {
                load_kmerge_tile<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A_ld, B_ld, m, n, m0, n0, k0_ld, K_ld, lda_ld, ldb_ld, full_mn, tid);
                cp_async_commit();
                wr = (wr + 1) % STAGES;
                adv_ld();
                cp_async_wait<STAGES - 1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            double* Ab = As + rd * A_STR;
            double* Bb = Bs + rd * B_STR;
            int rb = mw * 16;
            double a[8];
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                a[2 * p]     = al_cur * Ab[SWZ(rb + g, t + 4 * p)];
                a[2 * p + 1] = al_cur * Ab[SWZ(rb + g + 8, t + 4 * p)];
            }
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ni++) {
                int cb = nw * NW_COLS + ni * 8;
                double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bb[SWZ(cb + g, t + 4 * p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            __syncthreads();
            rd = (rd + 1) % STAGES;
            k0 += 16;
            if (k0 >= K_cur) {
                sp++;
                k0 = 0;
                if (sp < sp1) { K_cur = sk[sp]; al_cur = sal[sp]; }
            }
        }
    }

    double* C = (double*)tPC[task];
    double beta = tbeta[task];
    int row_base = m0 + mw * 16;
    int r0 = row_base + g, r1 = row_base + g + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++) {
        int col_base = n0 + nw * NW_COLS + ni * 8;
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

#define DEF_KMERGE(BN, WM, TH, MB, ST) \
extern "C" __global__ __launch_bounds__(TH, MB) void kmerge_b##BN##_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tldc, \
    const int* __restrict__ tsp_start, const int* __restrict__ tsp_end, const double* __restrict__ tbeta, \
    const i64* __restrict__ tPC, const i64* __restrict__ sPA, const i64* __restrict__ sPB, \
    const int* __restrict__ sk, const int* __restrict__ slda, const int* __restrict__ sldb, const double* __restrict__ sal) \
{ kmerge_wm_impl<WM, BN, ST>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tldc, tsp_start, tsp_end, tbeta, tPC, sPA, sPB, sk, slda, sldb, sal); }

DEF_KMERGE(128, 2, 128, 2, 4)
DEF_KMERGE(128, 3, 192, 2, 4)
DEF_KMERGE(128, 4, 256, 2, 4)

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
__device__ __forceinline__ void load_stage1_b64(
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

// Exact V2 Stage-1 SM90 MMA kernel (BM = 16*WM x 64 x 16, static 2-stage smem, direct C store)
template <int WM>
__device__ __forceinline__ void stage1_b64_impl(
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
        load_stage1_b64<WM>(As[0], Bs[0], A, B, m, n, m0, n0, 0, K, lda, ldb, full_mn, tid);
        cp_async_commit();

        for (int k0 = 0; k0 < K; k0 += 16) {
            int k_next = k0 + 16;
            bool has_next = (k_next < K);
            if (has_next) {
                int nb = buf ^ 1;
                load_stage1_b64<WM>(As[nb], Bs[nb], A, B, m, n, m0, n0, k_next, K, lda, ldb, full_mn, tid);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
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

#define DEF_STAGE1_B64(WM, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void stage1_b64_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk, \
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc, \
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC) \
{ stage1_b64_impl<WM>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tk, tlda, tldb, tldc, tPA, tPB, tPC); }

DEF_STAGE1_B64(2, 128, 2)
DEF_STAGE1_B64(3, 192, 2)
DEF_STAGE1_B64(4, 256, 2)
DEF_STAGE1_B64(5, 320, 1)

template <int WM, int BN>
__device__ __forceinline__ void load_stage1_tile(
    double* __restrict__ As_buf, double* __restrict__ Bs_buf,
    const double* __restrict__ A, const double* __restrict__ B,
    int m, int n, int m0, int n0, int k0, int K, int lda, int ldb,
    bool full_mn, int tid)
{
    constexpr int THREADS = 64 * WM;
    constexpr int B_ELEMS = BN * 16;
    constexpr int K_SHIFT = (BN == 64) ? 6 : 7;
    constexpr int C_MASK = BN - 1;
    if (full_mn && k0 + 16 <= K) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int idx = tid + e * THREADS;
            int rr = idx >> 4, kk = idx & 15;
            cp_async_8B_fast(&As_buf[SWZ(rr, kk)], &A[(i64)(m0 + rr) * lda + (k0 + kk)]);
        }
        #pragma unroll
        for (int idx = tid; idx < B_ELEMS; idx += THREADS) {
            int k_b = idx >> K_SHIFT, c_b = idx & C_MASK;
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
        for (int idx = tid; idx < B_ELEMS; idx += THREADS) {
            int k_b = idx >> K_SHIFT, c_b = idx & C_MASK;
            int gc = n0 + c_b, gkb = k0 + k_b;
            bool pb = (gkb < K && gc < n);
            cp_async_8B(&Bs_buf[SWZ(c_b, k_b)], pb ? &B[(i64)gkb * ldb + gc] : B, pb);
        }
    }
}

// Stage-1 SM90 MMA kernel via transpose identity with coalesced SMEM C epilogue
template <int WM, int BN, int STAGES>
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
    constexpr int A_STR = BM * 16;
    constexpr int B_STR = BN * 16;
    constexpr int THREADS = 64 * WM;
    constexpr int N_ITERS = BN / 16;
    constexpr int NW_COLS = BN / 2;
    constexpr int K_SHIFT = (BN == 64) ? 6 : 7;
    constexpr int C_MASK = BN - 1;

    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], K = tk[task];
    int lda = tlda[task], ldb = tldb[task];
    int m0 = tile_m0[tile], n0 = tile_n0[tile];
    const double* A = (const double*)tPA[task];
    const double* B = (const double*)tPB[task];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int mw = warp >> 1;
    int nw = warp & 1;
    int g = lane >> 2;
    int t = lane & 3;

    extern __shared__ double smem[];
    double* As = smem;
    double* Bs = smem + STAGES * A_STR;

    double acc[N_ITERS][4];
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    if (K > 0) {
        bool full_mn = (m0 + BM <= m && n0 + BN <= n);
        int k_ld = 0, wr = 0;
        #pragma unroll
        for (int s = 0; s < STAGES - 1; s++) {
            if (k_ld < K) {
                load_stage1_tile<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A, B, m, n, m0, n0, k_ld, K, lda, ldb, full_mn, tid);
                cp_async_commit();
                wr = (wr + 1) % STAGES;
                k_ld += 16;
            }
        }
        int rd = 0;
        for (int k0 = 0; k0 < K; k0 += 16) {
            if (k_ld < K) {
                load_stage1_tile<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A, B, m, n, m0, n0, k_ld, K, lda, ldb, full_mn, tid);
                cp_async_commit();
                wr = (wr + 1) % STAGES;
                k_ld += 16;
                cp_async_wait<STAGES - 1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            double* Ab = As + rd * A_STR;
            double* Bb = Bs + rd * B_STR;
            int rb = mw * 16;
            double a[8];
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                a[2 * p]     = Ab[SWZ(rb + g, t + 4 * p)];
                a[2 * p + 1] = Ab[SWZ(rb + g + 8, t + 4 * p)];
            }
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ni++) {
                int cb = nw * NW_COLS + ni * 8;
                double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bb[SWZ(cb + g, t + 4 * p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            __syncthreads();
            rd = (rd + 1) % STAGES;
        }
    }

    int ldc = tldc[task];
    double* C = (double*)tPC[task];
    double* Cs = smem;
    int r0 = mw * 16 + g, r1 = mw * 16 + g + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++) {
        int c0 = nw * NW_COLS + ni * 8 + 2 * t;
        Cs[r0 * BN + c0]     = acc[ni][0];
        Cs[r0 * BN + c0 + 1] = acc[ni][1];
        Cs[r1 * BN + c0]     = acc[ni][2];
        Cs[r1 * BN + c0 + 1] = acc[ni][3];
    }
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        int rr = idx >> K_SHIFT, cc = idx & C_MASK;
        if (m0 + rr < m && n0 + cc < n) {
            C[(i64)(m0 + rr) * ldc + (n0 + cc)] = Cs[idx];
        }
    }
}

#define DEF_STAGE1(BN, WM, TH, MB, ST) \
extern "C" __global__ __launch_bounds__(TH, MB) void stage1_b##BN##_w##WM( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk, \
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc, \
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC) \
{ stage1_wm_impl<WM, BN, ST>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tk, tlda, tldb, tldc, tPA, tPB, tPC); }

DEF_STAGE1(128, 2, 128, 2, 3)
DEF_STAGE1(128, 3, 192, 2, 3)
DEF_STAGE1(128, 4, 256, 1, 3)
'''

_SM90_MOD = {}
_WMS_BY_BN = {64: (2, 3, 4, 5), 128: (2, 3, 4)}
_KM_STAGES_BY_BN = {64: 2, 128: 4}
_S1_STAGES_BY_BN = {64: 2, 128: 3}
_TILE_CACHE = {}
_TILE_CACHE_LOCK = threading.Lock()


def _smem_bytes_km(bm, bn):
    return 0 if bn == 64 else _KM_STAGES_BY_BN[bn] * (bm + bn) * 16 * 8


def _smem_bytes_s1(bm, bn):
    return 0 if bn == 64 else max(_S1_STAGES_BY_BN[bn] * (bm + bn) * 16 * 8, bm * bn * 8)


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


def _cache_dir():
    d = os.environ.get('CUPY_CACHE_DIR') or os.environ.get('EDC_CACHE') or os.path.expanduser('~/.cache/su2ed_kernels')
    os.makedirs(d, exist_ok=True)
    return d


def _src_hash():
    return hashlib.sha256(_SM90_SRC.encode('utf-8')).hexdigest()[:16]


def _get_sm90_kernels():
    dev = cp.cuda.runtime.getDevice()
    if dev not in _SM90_MOD:
        nvcc_path = _find_nvcc()
        if nvcc_path is None:
            raise RuntimeError('nvcc not found for sm_90 kernel compilation')
        cache_dir = _cache_dir()
        cubin_path = os.path.join(cache_dir, f'sm90_su2ed_{_src_hash()}.cubin')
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
        km_fns = {}
        s1_fns = {}
        for bn, wms in _WMS_BY_BN.items():
            for wm in wms:
                bm = 16 * wm
                fk = mod.get_function(f'kmerge_b{bn}_w{wm}')
                if bn != 64:
                    fk.max_dynamic_shared_size_bytes = _smem_bytes_km(bm, bn)
                km_fns[bm, bn] = fk
                fs = mod.get_function(f'stage1_b{bn}_w{wm}')
                if bn != 64:
                    fs.max_dynamic_shared_size_bytes = _smem_bytes_s1(bm, bn)
                s1_fns[bm, bn] = fs
        _SM90_MOD[dev] = (km_fns, mod.get_function('kmerge_small_f64'), s1_fns)
    return _SM90_MOD[dev]


def _pick_bm_for_bn(M_arr, bn):
    """Choose BM minimizing padded rows for a fixed BN."""
    M64 = M_arr.astype(np.int64)
    if bn == 64:
        bms = (80, 64, 48, 32)
    else:
        return np.where(M64 <= 32, 32,
               np.where(M64 <= 48, 48,
               np.where(M64 <= 64, 64,
               np.where(M64 <= 96, 48, 64)))).astype(np.int32)
    best_pad = np.full(len(M_arr), np.iinfo(np.int64).max, dtype=np.int64)
    best_bm = np.full(len(M_arr), 80, dtype=np.int32)
    for bm in bms:
        pad = ((M64 + bm - 1) // bm) * bm
        better = pad < best_pad
        best_pad = np.where(better, pad, best_pad)
        best_bm = np.where(better, bm, best_bm)
    return best_bm


_M_CANDS = {
    32:  ((32, 64), (32, 128)),
    48:  ((48, 64), (32, 64), (48, 128)),
    64:  ((64, 64), (48, 64), (64, 128), (48, 128)),
    74:  ((80, 64), (64, 64), (48, 128), (64, 128)),
    92:  ((80, 64), (64, 64), (48, 64), (48, 128), (64, 128)),
    224: ((80, 64), (64, 64), (48, 128), (64, 128)),
}


def _quantize_shapes(m_arr, n_arr):
    m64 = np.asarray(m_arr, np.int32)
    n64 = np.asarray(n_arr, np.int32)
    mc = np.where(m64 <= 32, 32,
         np.where(m64 <= 48, 48,
         np.where(m64 <= 64, 64,
         np.where(m64 <= 80, 74,
         np.where(m64 <= 96, 92, 224))))).astype(np.int32)
    nc = np.where(n64 <= 128, 96,
         np.where(n64 <= 512, 384,
         np.where(n64 <= 2048, 1536, 4096))).astype(np.int32)
    return mc, nc


def _tile_cache_path(dev):
    props = cp.cuda.runtime.getDeviceProperties(dev)
    name = props['name'].decode('utf-8', 'ignore') if isinstance(props['name'], bytes) else str(props['name'])
    dev_tag = hashlib.sha256(name.encode('utf-8')).hexdigest()[:8]
    return os.path.join(_cache_dir(), f'sm90_tile_cache_v3_{dev_tag}_{_src_hash()}.json')


def _load_tile_cache(dev):
    with _TILE_CACHE_LOCK:
        if dev in _TILE_CACHE:
            return dict(_TILE_CACHE[dev])
        p = _tile_cache_path(dev)
        d = {}
        if os.path.exists(p):
            try:
                with open(p, 'r') as f:
                    raw = json.load(f)
                d = {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
            except Exception:
                d = {}
        _TILE_CACHE[dev] = d
        return dict(d)


def _save_tile_cache(dev, new_entries):
    p = _tile_cache_path(dev)
    lock_p = f'{p}.lock'
    tmp = f'{p}.{os.getpid()}.{threading.get_ident()}.tmp'
    with _TILE_CACHE_LOCK:
        try:
            import fcntl
        except ImportError:
            fcntl = None
        lf = open(lock_p, 'w') if fcntl is not None else None
        try:
            if lf is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            merged = {}
            if os.path.exists(p):
                try:
                    with open(p, 'r') as f:
                        raw = json.load(f)
                    merged = {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
                except Exception:
                    merged = {}
            merged.update(_TILE_CACHE.get(dev, {}))
            merged.update(new_entries)
            _TILE_CACHE[dev] = merged
            with open(tmp, 'w') as f:
                json.dump({k: [int(v[0]), int(v[1])] for k, v in merged.items()}, f, sort_keys=True)
            os.replace(tmp, p)
        finally:
            if lf is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                lf.close()


def _tune_bucket(stage, m_cls, n_cls):
    """Micro-time valid (bm, bn) candidates on a tiny <=12 MB synthetic probe for one coarse (m_cls, n_cls) bucket."""
    km_fns, _, s1_fns = _get_sm90_kernels()
    m_p = int(m_cls)
    n_probe = min(int(n_cls), 2048 if m_p > 96 else 4096)
    large_n = int(n_cls) >= 1536
    rep = 12 if large_n else (8 if int(n_cls) <= 128 else 12)
    b_slots = 6 if large_n else 1
    c_elems = m_p * n_probe
    c_slots = rep
    cands = _M_CANDS[m_p]

    e0 = cp.cuda.Event()
    e1 = cp.cuda.Event()

    if stage == 'km':
        k_sp = 64 if large_n else 32
        n_sp = 12 if large_n else 2
        A_buf = cp.ones((n_sp, k_sp * m_p), dtype=cp.float64)
        B_buf = cp.ones((b_slots, n_probe * k_sp), dtype=cp.float64)
        C_buf = cp.zeros((c_slots, c_elems), dtype=cp.float64)
        tm_g = cp.full((rep,), m_p, dtype=cp.int32)
        tn_g = cp.full((rep,), n_probe, dtype=cp.int32)
        tPC_g = cp.asarray(np.array([int(C_buf.data.ptr) + (i % c_slots) * c_elems * 8 for i in range(rep)], dtype=np.int64))
        tbeta_g = cp.zeros((rep,), dtype=cp.float64)
        tsp_st = cp.arange(0, rep * n_sp, n_sp, dtype=cp.int32)
        tsp_en = tsp_st + n_sp
        tot_sp = rep * n_sp
        sPA_g = cp.asarray(np.array([int(A_buf.data.ptr) + (s % n_sp) * k_sp * m_p * 8 for s in range(tot_sp)], dtype=np.int64))
        sPB_g = cp.asarray(np.array([int(B_buf.data.ptr) + (s % b_slots) * n_probe * k_sp * 8 for s in range(tot_sp)], dtype=np.int64))
        sk_g = cp.full((tot_sp,), k_sp, dtype=cp.int32)
        sal_g = cp.ones((tot_sp,), dtype=cp.float64)
    else:
        k_probe = 128 if large_n else 64
        A_buf = cp.ones((b_slots, m_p * k_probe), dtype=cp.float64)
        B_buf = cp.ones((b_slots, k_probe * n_probe), dtype=cp.float64)
        C_buf = cp.zeros((c_slots, c_elems), dtype=cp.float64)
        tm_g = cp.full((rep,), m_p, dtype=cp.int32)
        tn_g = cp.full((rep,), n_probe, dtype=cp.int32)
        tk_g = cp.full((rep,), k_probe, dtype=cp.int32)
        tPA_g = cp.asarray(np.array([int(A_buf.data.ptr) + (i % b_slots) * m_p * k_probe * 8 for i in range(rep)], dtype=np.int64))
        tPB_g = cp.asarray(np.array([int(B_buf.data.ptr) + (i % b_slots) * k_probe * n_probe * 8 for i in range(rep)], dtype=np.int64))
        tPC_g = cp.asarray(np.array([int(C_buf.data.ptr) + (i % c_slots) * c_elems * 8 for i in range(rep)], dtype=cp.int64))

    results = {}
    for bm, bn in cands:
        nm = (m_p + bm - 1) // bm
        nn = (n_probe + bn - 1) // bn
        tot_t = rep * nm * nn
        tt_np = np.repeat(np.arange(rep, dtype=np.int32), nm * nn)
        local = np.tile(np.arange(nm * nn, dtype=np.int32), rep)
        tm0_np = ((local // nn) * bm).astype(np.int32)
        tn0_np = ((local % nn) * bn).astype(np.int32)
        tt_g = cp.asarray(tt_np)
        tm0_g = cp.asarray(tm0_np)
        tn0_g = cp.asarray(tn0_np)

        if stage == 'km':
            fn = km_fns[bm, bn]
            sm = _smem_bytes_km(bm, bn)
            args = (np.int32(tot_t), tt_g, tm0_g, tn0_g, tm_g, tn_g, tm_g, tsp_st, tsp_en, tbeta_g, tPC_g, sPA_g, sPB_g, sk_g, sk_g, sk_g, sal_g)
        else:
            fn = s1_fns[bm, bn]
            sm = _smem_bytes_s1(bm, bn)
            args = (np.int32(tot_t), tt_g, tm0_g, tn0_g, tm_g, tn_g, tk_g, tk_g, tn_g, tn_g, tPA_g, tPB_g, tPC_g)

        fn((tot_t,), (4 * bm,), args, shared_mem=sm)
        ts = []
        for _ in range(3):
            e0.record()
            fn((tot_t,), (4 * bm,), args, shared_mem=sm)
            e1.record()
            e1.synchronize()
            ts.append(cp.cuda.get_elapsed_time(e0, e1))
        results[bm, bn] = float(np.median(ts))

    del A_buf, B_buf, C_buf
    b64 = [(t_ms, cfg) for cfg, t_ms in results.items() if cfg[1] == 64]
    b128 = [(t_ms, cfg) for cfg, t_ms in results.items() if cfg[1] == 128]
    best64 = min(b64) if b64 else None
    best128 = min(b128) if b128 else None
    if best128 is not None and (best64 is None or best128[0] < 0.98 * best64[0]):
        return best128[1]
    return best64[1]


def _select_tiles(stage, m_arr, n_arr, k_arr):
    """Select (bm, bn) per task using cached empirical micro-timings (or deterministic fallback)."""
    force_bn = os.environ.get('SU2ED_FORCE_BN', '')
    if force_bn in ('64', '128'):
        bn_v = int(force_bn)
        return _pick_bm_for_bn(m_arr, bn_v), np.full(len(m_arr), bn_v, dtype=np.int32)
    if os.environ.get('SU2ED_TILE_AUTOTUNE', '1') == '0':
        bn = np.where(np.asarray(n_arr, np.int32) <= 256, 64, 128).astype(np.int32)
        bm = np.where(bn == 64, _pick_bm_for_bn(m_arr, 64), _pick_bm_for_bn(m_arr, 128)).astype(np.int32)
        return bm, bn

    dev = cp.cuda.runtime.getDevice()
    cache = _load_tile_cache(dev)
    mc, nc = _quantize_shapes(m_arr, n_arr)
    keys_arr = np.stack([mc, nc], axis=1)
    u_keys, inv = np.unique(keys_arr, axis=0, return_inverse=True)

    new_entries = {}
    u_bm = np.empty(len(u_keys), dtype=np.int32)
    u_bn = np.empty(len(u_keys), dtype=np.int32)
    for idx, (m_v, n_v) in enumerate(u_keys.tolist()):
        ckey = f'{stage}_{m_v}_{n_v}'
        cfg = cache.get(ckey)
        if cfg is None:
            cfg = _tune_bucket(stage, m_v, n_v)
            cache[ckey] = cfg
            new_entries[ckey] = cfg
        u_bm[idx], u_bn[idx] = cfg
    if new_entries:
        _save_tile_cache(dev, new_entries)
    return u_bm[inv], u_bn[inv]


def get_tile_cache_summary():
    """Return current device's tile selection cache dict for diagnostics."""
    dev = cp.cuda.runtime.getDevice()
    return dict(_load_tile_cache(dev))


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
    host_staged = _is_host_staged()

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
        if host_staged:
            return (int(len(t_task)), t_task, t_m0, t_n0)
        return (int(len(t_task)), cp.asarray(t_task), cp.asarray(t_m0) if t_m0 is not None else None, cp.asarray(t_n0))

    small_ids = np.flatnonzero(small_mask)
    mma_ids = np.flatnonzero(~small_mask)
    mma_buckets = {}
    if len(mma_ids):
        bms, bns = _select_tiles('km', tm[mma_ids], tn[mma_ids], ktot[mma_ids])
        for bn in (64, 128):
            for wm in _WMS_BY_BN[bn]:
                bm = 16 * wm
                sub = mma_ids[(bms == bm) & (bns == bn)]
                if len(sub):
                    mma_buckets[bm, bn] = make_tiles(sub, bm, bn)

    small_tiles = make_tiles(small_ids, 0, 32)
    st32 = st.astype(np.int32)
    en32 = en.astype(np.int32)
    sPA_np = np.ascontiguousarray(A_arr[o], np.int64)
    sPB_np = np.ascontiguousarray(B_arr[o], np.int64)
    slda_np = np.ascontiguousarray(ld_arr[o], np.int32)
    sal_np = np.ascontiguousarray(al_arr[o], np.float64)

    if host_staged:
        arrs = [tm, tn, st32, en32, tbeta, tPC, sPA_np, sPB_np, sk, slda_np, sal_np]
        base_n = len(arrs)
        sm_slice = None
        if small_tiles is not None:
            sm_slice = (small_tiles[0], base_n, base_n + 2)
            arrs.extend([small_tiles[1], small_tiles[3]])
            base_n += 2
        mma_slices = {}
        for cfg, (nt, tt, tm0, tn0) in mma_buckets.items():
            mma_slices[cfg] = (nt, base_n, base_n + 3)
            arrs.extend([tt, tm0, tn0])
            base_n += 3
        blob, specs, pmem = _pack_host_arrays(arrs)
        return dict(host_staged=True, blob=blob, specs=specs, pmem=pmem, sm_slice=sm_slice, mma_slices=mma_slices)

    tm_gpu = cp.asarray(tm)
    sk_gpu = cp.asarray(sk)
    return dict(
        host_staged=False,
        small_tiles=small_tiles,
        mma_buckets=mma_buckets,
        tm=tm_gpu, tn=cp.asarray(tn), tldc=tm_gpu,
        tsp_start=cp.asarray(st32), tsp_end=cp.asarray(en32),
        tbeta=cp.asarray(tbeta), tPC=cp.asarray(tPC),
        sPA=cp.asarray(sPA_np), sPB=cp.asarray(sPB_np),
        sk=sk_gpu, slda=cp.asarray(slda_np), sldb=sk_gpu, sal=cp.asarray(sal_np),
    )


def run_kmerge(plan):
    if plan is None:
        return
    k_mma_map, k_small, _ = _get_sm90_kernels()
    if plan.get('host_staged'):
        views = _stage_to_device(plan['blob'], plan['specs'], plan.get('pmem'))
        tm_g, tn_g, st_g, en_g, tbeta_g, tPC_g, sPA_g, sPB_g, sk_g, slda_g, sal_g = views[:11]
        if plan['sm_slice'] is not None:
            nt, i0, i1 = plan['sm_slice']
            tt, tn0 = views[i0:i1]
            k_small((nt,), (128,), (
                np.int32(nt), tt, tn0,
                tm_g, tn_g, tm_g, st_g, en_g, tbeta_g, tPC_g,
                sPA_g, sPB_g, sk_g, slda_g, sk_g, sal_g,
            ))
        for (bm, bn), (nt, i0, i1) in plan['mma_slices'].items():
            tt, tm0, tn0 = views[i0:i1]
            k_mma_map[bm, bn]((nt,), (4 * bm,), (
                np.int32(nt), tt, tm0, tn0,
                tm_g, tn_g, tm_g, st_g, en_g, tbeta_g, tPC_g,
                sPA_g, sPB_g, sk_g, slda_g, sk_g, sal_g,
            ), shared_mem=_smem_bytes_km(bm, bn))
        return

    if plan['small_tiles'] is not None:
        nt, tt, _, tn0 = plan['small_tiles']
        k_small((nt,), (128,), (
            np.int32(nt), tt, tn0,
            plan['tm'], plan['tn'], plan['tldc'], plan['tsp_start'], plan['tsp_end'], plan['tbeta'], plan['tPC'],
            plan['sPA'], plan['sPB'], plan['sk'], plan['slda'], plan['sldb'], plan['sal'],
        ))
    for (bm, bn), (nt, tt, tm0, tn0) in plan['mma_buckets'].items():
        k_mma_map[bm, bn]((nt,), (4 * bm,), (
            np.int32(nt), tt, tm0, tn0,
            plan['tm'], plan['tn'], plan['tldc'], plan['tsp_start'], plan['tsp_end'], plan['tbeta'], plan['tPC'],
            plan['sPA'], plan['sPB'], plan['sk'], plan['slda'], plan['sldb'], plan['sal'],
        ), shared_mem=_smem_bytes_km(bm, bn))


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
        bms, bns = _select_tiles('s1', ms, ns, ks)
        host_staged = _is_host_staged()
        buckets = {}
        for bn in (64, 128):
            for wm in _WMS_BY_BN[bn]:
                bm = 16 * wm
                sel = np.flatnonzero((bms == bm) & (bns == bn))
                if not len(sel):
                    continue
                nm = (ms[sel] + bm - 1) // bm; nn = (ns[sel] + bn - 1) // bn
                tot_t = nm * nn
                t_task = np.repeat(sel.astype(np.int32), tot_t)
                starts = np.repeat(np.cumsum(tot_t) - tot_t, tot_t)
                local = np.arange(len(t_task), dtype=np.int32) - starts
                nn_rep = np.repeat(nn, tot_t)
                t_m0 = ((local // nn_rep) * bm).astype(np.int32)
                t_n0 = ((local % nn_rep) * bn).astype(np.int32)
                if host_staged:
                    buckets[bm, bn] = (int(len(t_task)), t_task, t_m0, t_n0)
                else:
                    buckets[bm, bn] = (int(len(t_task)), cp.asarray(t_task), cp.asarray(t_m0), cp.asarray(t_n0))
        tlda_np = ldb_arr[mma_ids].astype(np.int32)
        tPA_np = np.ascontiguousarray(B_arr[mma_ids], np.int64)
        tPB_np = np.ascontiguousarray(A_arr[mma_ids], np.int64)
        tPC_np = np.ascontiguousarray(C_arr[mma_ids], np.int64)
        if host_staged:
            arrs = [ms, ns, ks, tlda_np, tPA_np, tPB_np, tPC_np]
            base_n = len(arrs)
            bslices = {}
            for cfg, (nt, tt, tm0, tn0) in buckets.items():
                bslices[cfg] = (nt, base_n, base_n + 3)
                arrs.extend([tt, tm0, tn0])
                base_n += 3
            blob, specs, pmem = _pack_host_arrays(arrs)
            mma_plan = dict(host_staged=True, blob=blob, specs=specs, pmem=pmem, bslices=bslices)
        else:
            ns_gpu = cp.asarray(ns)
            mma_plan = dict(
                host_staged=False,
                buckets=buckets,
                tm=cp.asarray(ms), tn=ns_gpu, tk=cp.asarray(ks),
                tlda=cp.asarray(tlda_np), tldb=ns_gpu, tldc=ns_gpu,
                tPA=cp.asarray(tPA_np), tPB=cp.asarray(tPB_np), tPC=cp.asarray(tPC_np),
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
        if mp.get('host_staged'):
            views = _stage_to_device(mp['blob'], mp['specs'], mp.get('pmem'))
            ms_g, ns_g, ks_g, tlda_g, tPA_g, tPB_g, tPC_g = views[:7]
            for (bm, bn), (nt, i0, i1) in mp['bslices'].items():
                tt, tm0, tn0 = views[i0:i1]
                k_s1_map[bm, bn]((nt,), (4 * bm,), (
                    np.int32(nt), tt, tm0, tn0,
                    ms_g, ns_g, ks_g, tlda_g, ns_g, ns_g,
                    tPA_g, tPB_g, tPC_g,
                ), shared_mem=_smem_bytes_s1(bm, bn))
        else:
            for (bm, bn), (nt, tt, tm0, tn0) in mp['buckets'].items():
                k_s1_map[bm, bn]((nt,), (4 * bm,), (
                    np.int32(nt), tt, tm0, tn0,
                    mp['tm'], mp['tn'], mp['tk'], mp['tlda'], mp['tldb'], mp['tldc'],
                    mp['tPA'], mp['tPB'], mp['tPC'],
                ), shared_mem=_smem_bytes_s1(bm, bn))
