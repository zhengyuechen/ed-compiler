#!/usr/bin/env python3
import os, subprocess, tempfile
import numpy as np
import cupy as cp

SRC = r"""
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

__device__ __forceinline__ void cp_async_16B_fast(double* dst_smem, const double* src_gmem) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait();
template <> __device__ __forceinline__ void cp_async_wait<0>() { asm volatile("cp.async.wait_group 0;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<1>() { asm volatile("cp.async.wait_group 1;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<2>() { asm volatile("cp.async.wait_group 2;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<3>() { asm volatile("cp.async.wait_group 3;\n" ::); }

template <int WM, int BN, bool USE16B>
__device__ __forceinline__ void load_km_v3(
    double* __restrict__ As_buf, double* __restrict__ Bs_buf,
    const double* __restrict__ A, const double* __restrict__ B,
    int m, int n, int m0, int n0, int k0, int K, int lda, int ldb,
    bool full_mn, int tid)
{
    constexpr int BM = 16 * WM;
    constexpr int THREADS = 64 * WM;
    constexpr int B_ELEMS = BN * 16;
    if (USE16B && full_mn && k0 + 16 <= K && ((lda & 1) == 0) && ((ldb & 1) == 0)
        && ((((unsigned long long)A) & 15ULL) == 0ULL) && ((((unsigned long long)B) & 15ULL) == 0ULL)) {
        for (int idx = tid; idx < BM * 8; idx += THREADS) {
            int rr = idx >> 3, k2 = (idx & 7) << 1;
            cp_async_16B_fast(&As_buf[SWZ(rr, k2)], &A[(k0 + k2) + (i64)(m0 + rr) * lda]);
        }
        for (int idx = tid; idx < BN * 8; idx += THREADS) {
            int rr = idx >> 3, k2 = (idx & 7) << 1;
            cp_async_16B_fast(&Bs_buf[SWZ(rr, k2)], &B[(k0 + k2) + (i64)(n0 + rr) * ldb]);
        }
    } else if (full_mn && k0 + 16 <= K) {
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

template <int WM, int WN_MMA, int STAGES, bool USE16B>
__device__ __forceinline__ void km_v3_impl(
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0,
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tldc,
    const int* __restrict__ tsp_start, const int* __restrict__ tsp_end, const double* __restrict__ tbeta,
    const i64* __restrict__ tPC, const i64* __restrict__ sPA, const i64* __restrict__ sPB,
    const int* __restrict__ sk, const int* __restrict__ slda, const int* __restrict__ sldb, const double* __restrict__ sal)
{
    constexpr int BM = 16 * WM;
    constexpr int BN = 16 * WN_MMA;
    constexpr int A_STR = BM * 16;
    constexpr int B_STR = BN * 16;

    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], ldc = tldc[task];
    int m0 = tile_m0[tile], n0 = tile_n0[tile];
    int sp0 = tsp_start[task], sp1 = tsp_end[task];

    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int mw = warp >> 1, nw = warp & 1;
    int g = lane >> 2, t = lane & 3;

    extern __shared__ double smem[];
    double* As = smem;
    double* Bs = smem + STAGES * A_STR;

    double acc[WN_MMA][4];
    #pragma unroll
    for (int ni = 0; ni < WN_MMA; ni++)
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
                load_km_v3<WM, BN, USE16B>(As + wr * A_STR, Bs + wr * B_STR, A_ld, B_ld, m, n, m0, n0, k0_ld, K_ld, lda_ld, ldb_ld, full_mn, tid);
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
                load_km_v3<WM, BN, USE16B>(As + wr * A_STR, Bs + wr * B_STR, A_ld, B_ld, m, n, m0, n0, k0_ld, K_ld, lda_ld, ldb_ld, full_mn, tid);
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
            for (int ni = 0; ni < WN_MMA; ni++) {
                int cb = nw * (BN / 2) + ni * 8;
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
    for (int ni = 0; ni < WN_MMA; ni++) {
        int col_base = n0 + nw * (BN / 2) + ni * 8;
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

#define DEF_KM_V3(NAME, WM, WN_MMA, ST, U16, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void NAME( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tldc, \
    const int* __restrict__ tsp_start, const int* __restrict__ tsp_end, const double* __restrict__ tbeta, \
    const i64* __restrict__ tPC, const i64* __restrict__ sPA, const i64* __restrict__ sPB, \
    const int* __restrict__ sk, const int* __restrict__ slda, const int* __restrict__ sldb, const double* __restrict__ sal) \
{ km_v3_impl<WM, WN_MMA, ST, U16>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tldc, tsp_start, tsp_end, tbeta, tPC, sPA, sPB, sk, slda, sldb, sal); }

DEF_KM_V3(v3_80x64_s2,      5, 4, 2, false, 320, 1)
DEF_KM_V3(v3_80x64_s4,      5, 4, 4, false, 320, 1)
DEF_KM_V3(v3_80x128_s3,     5, 8, 3, false, 320, 1)
DEF_KM_V3(v3_80x128_s3_16B, 5, 8, 3, true,  320, 1)
DEF_KM_V3(v3_80x128_s4,     5, 8, 4, false, 320, 1)
DEF_KM_V3(v3_64x128_s4,     4, 8, 4, false, 256, 2)
DEF_KM_V3(v3_48x128_s4,     3, 8, 4, false, 192, 2)

template <int WM, int BN>
__device__ __forceinline__ void load_s1_v3(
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
            cp_async_8B_fast(&As_buf[SWZ(rr, kk)], &A[(i64)(m0 + rr) * lda + (k0 + kk)]);
        }
        #pragma unroll
        for (int idx = tid; idx < B_ELEMS; idx += THREADS) {
            int k_b = idx / BN, c_b = idx % BN;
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
            int k_b = idx / BN, c_b = idx % BN;
            int gc = n0 + c_b, gkb = k0 + k_b;
            bool pb = (gkb < K && gc < n);
            cp_async_8B(&Bs_buf[SWZ(c_b, k_b)], pb ? &B[(i64)gkb * ldb + gc] : B, pb);
        }
    }
}

template <int WM, int WN_MMA, int STAGES, bool SMEM_C>
__device__ __forceinline__ void s1_v3_impl(
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0,
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk,
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc,
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC)
{
    constexpr int BM = 16 * WM;
    constexpr int BN = 16 * WN_MMA;
    constexpr int A_STR = BM * 16;
    constexpr int B_STR = BN * 16;
    constexpr int THREADS = 64 * WM;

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
    int warp = tid >> 5, lane = tid & 31;
    int mw = warp >> 1, nw = warp & 1;
    int g = lane >> 2, t = lane & 3;

    extern __shared__ double smem[];
    double* As = smem;
    double* Bs = smem + STAGES * A_STR;

    double acc[WN_MMA][4];
    #pragma unroll
    for (int ni = 0; ni < WN_MMA; ni++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    if (K > 0) {
        bool full_mn = (m0 + BM <= m && n0 + BN <= n);
        int k_ld = 0, wr = 0;
        #pragma unroll
        for (int s = 0; s < STAGES - 1; s++) {
            if (k_ld < K) {
                load_s1_v3<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A, B, m, n, m0, n0, k_ld, K, lda, ldb, full_mn, tid);
                cp_async_commit();
                wr = (wr + 1) % STAGES;
                k_ld += 16;
            }
        }
        int rd = 0;
        for (int k0 = 0; k0 < K; k0 += 16) {
            if (k_ld < K) {
                load_s1_v3<WM, BN>(As + wr * A_STR, Bs + wr * B_STR, A, B, m, n, m0, n0, k_ld, K, lda, ldb, full_mn, tid);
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
            for (int ni = 0; ni < WN_MMA; ni++) {
                int cb = nw * (BN / 2) + ni * 8;
                double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bb[SWZ(cb + g, t + 4 * p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            __syncthreads();
            rd = (rd + 1) % STAGES;
        }
    }

    if (SMEM_C) {
        double* Cs = smem;
        int r0 = mw * 16 + g, r1 = mw * 16 + g + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_MMA; ni++) {
            int c0 = nw * (BN / 2) + ni * 8 + 2 * t;
            Cs[r0 * BN + c0]     = acc[ni][0];
            Cs[r0 * BN + c0 + 1] = acc[ni][1];
            Cs[r1 * BN + c0]     = acc[ni][2];
            Cs[r1 * BN + c0 + 1] = acc[ni][3];
        }
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += THREADS) {
            int rr = idx / BN, cc = idx % BN;
            if (m0 + rr < m && n0 + cc < n) {
                C[(i64)(m0 + rr) * ldc + (n0 + cc)] = Cs[idx];
            }
        }
    } else {
        int row_base = m0 + mw * 16;
        int r0 = row_base + g, r1 = row_base + g + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_MMA; ni++) {
            int col_base = n0 + nw * (BN / 2) + ni * 8;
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
}

#define DEF_S1_V3(NAME, WM, WN_MMA, ST, SC, TH, MB) \
extern "C" __global__ __launch_bounds__(TH, MB) void NAME( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk, \
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc, \
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC) \
{ s1_v3_impl<WM, WN_MMA, ST, SC>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tk, tlda, tldb, tldc, tPA, tPB, tPC); }

DEF_S1_V3(s1_80x64_s2,       5, 4, 2, false, 320, 1)
DEF_S1_V3(s1_80x128_s3,      5, 8, 3, false, 320, 1)
DEF_S1_V3(s1_80x128_s3_smem, 5, 8, 3, true,  320, 1)
DEF_S1_V3(s1_80x128_s4_smem, 5, 8, 4, true,  320, 1)
"""

cache_d = os.environ.get("CUPY_CACHE_DIR", "/tmp")
os.makedirs(cache_d, exist_ok=True)
cubin_persist = os.path.join(cache_d, f"v3_bench_{os.getpid()}.cubin")
with tempfile.TemporaryDirectory() as td:
    cu = os.path.join(td, "v3.cu")
    open(cu, "w").write(SRC)
    r = subprocess.run(["/usr/local/cuda-13.1/bin/nvcc", "-arch=sm_90", "--cubin", "-O3", "-Xptxas", "-v", cu, "-o", cubin_persist], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Compiling entry" in line or "spill" in line or "Used " in line:
            print(line)
    assert r.returncode == 0
mod = cp.RawModule(path=cubin_persist)

km_configs = [
    ("v3_80x64_s2",      80, 64,  320, 2 * (80 + 64) * 16 * 8),
    ("v3_80x64_s4",      80, 64,  320, 4 * (80 + 64) * 16 * 8),
    ("v3_80x128_s3",     80, 128, 320, 3 * (80 + 128) * 16 * 8),
    ("v3_80x128_s3_16B", 80, 128, 320, 3 * (80 + 128) * 16 * 8),
    ("v3_80x128_s4",     80, 128, 320, 4 * (80 + 128) * 16 * 8),
    ("v3_64x128_s4",     64, 128, 256, 4 * (64 + 128) * 16 * 8),
    ("v3_48x128_s4",     48, 128, 192, 4 * (48 + 128) * 16 * 8),
]

for label, m, n, K, r_cnt, ntasks in [
    ("42b(74x5180x73,r=20,t=40)", 74, 5180, 73, 20, 40),
    ("42b(74x5180x73,r=40,t=20)", 74, 5180, 73, 40, 20),
    ("42b(44x5180x44,r=20,t=40)", 44, 5180, 44, 20, 40),
    ("48(224x48832x224,r=10,t=2)", 224, 48832, 224, 10, 2),
    ("48(224x48832x224,r=1,t=10)", 224, 48832, 224, 1, 10),
]:
    print(f"=== KM {label} ===")
    A = cp.random.randn(ntasks * r_cnt, m, K, dtype=cp.float64)
    B = cp.random.randn(ntasks * r_cnt, n, K, dtype=cp.float64)
    ref0 = cp.zeros((n, m), dtype=cp.float64)
    for rr in range(r_cnt):
        ref0 += B[rr] @ A[rr].T
    ref0_np = cp.asnumpy(ref0)

    tm = cp.full(ntasks, m, cp.int32); tn = cp.full(ntasks, n, cp.int32)
    tsp_st = cp.arange(0, ntasks * r_cnt, r_cnt, dtype=cp.int32)
    tsp_en = tsp_st + r_cnt
    tbeta = cp.zeros(ntasks, cp.float64)
    sPA = cp.array([A[i].data.ptr for i in range(ntasks * r_cnt)], cp.int64)
    sPB = cp.array([B[i].data.ptr for i in range(ntasks * r_cnt)], cp.int64)
    sk = cp.full(ntasks * r_cnt, K, cp.int32)
    sal = cp.ones(ntasks * r_cnt, cp.float64)

    for name, BM, BN, TH, smem_b in km_configs:
        fn = mod.get_function(name)
        fn.max_dynamic_shared_size_bytes = smem_b
        nm = (m + BM - 1) // BM; nn = (n + BN - 1) // BN
        tt = np.repeat(np.arange(ntasks, dtype=np.int32), nm * nn)
        loc = np.tile(np.arange(nm * nn, dtype=np.int32), ntasks)
        tm0 = cp.asarray((loc // nn) * BM, cp.int32)
        tn0 = cp.asarray((loc % nn) * BN, cp.int32)
        tt_g = cp.asarray(tt)
        C = cp.zeros((ntasks, n, m), dtype=cp.float64)
        tPC = cp.array([C[i].data.ptr for i in range(ntasks)], cp.int64)
        nt = len(tt)
        args = (np.int32(nt), tt_g, tm0, tn0, tm, tn, tm, tsp_st, tsp_en, tbeta, tPC, sPA, sPB, sk, sk, sk, sal)
        fn((nt,), (TH,), args, shared_mem=smem_b)
        cp.cuda.runtime.deviceSynchronize()
        err = float(np.abs(cp.asnumpy(C[0]) - ref0_np).max() / np.abs(ref0_np).max())
        ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
        ev0.record()
        for _ in range(10):
            fn((nt,), (TH,), args, shared_mem=smem_b)
        ev1.record(); ev1.synchronize()
        ms = cp.cuda.get_elapsed_time(ev0, ev1) / 10.0
        tf = (2.0 * m * n * K * r_cnt * ntasks / 1e12) / (ms / 1e3)
        print(f"  {name:16s}: {tf:6.2f} TF/s ({ms:6.2f} ms) rel_err={err:.2e}")

s1_configs = [
    ("s1_80x64_s2",       80, 64,  320, 2 * (80 + 64) * 16 * 8),
    ("s1_80x128_s3",      80, 128, 320, 3 * (80 + 128) * 16 * 8),
    ("s1_80x128_s3_smem", 80, 128, 320, max(3 * (80 + 128) * 16 * 8, 80 * 128 * 8)),
    ("s1_80x128_s4_smem", 80, 128, 320, max(4 * (80 + 128) * 16 * 8, 80 * 128 * 8)),
]

for label, M, N, K, ntasks in [
    ("42b(M=74,N=5180,K=73,t=400)", 74, 5180, 73, 400),
    ("48(M=224,N=48832,K=224,t=4)", 224, 48832, 224, 4),
]:
    print(f"=== S1 {label} ===")
    A = cp.random.randn(ntasks, M, K, dtype=cp.float64)
    B = cp.random.randn(ntasks, K, N, dtype=cp.float64)
    ref0_np = cp.asnumpy(A[0] @ B[0])
    tm = cp.full(ntasks, M, cp.int32); tn = cp.full(ntasks, N, cp.int32); tk = cp.full(ntasks, K, cp.int32)
    tlda = cp.full(ntasks, K, cp.int32); tldb = cp.full(ntasks, N, cp.int32)
    tPA = cp.array([A[i].data.ptr for i in range(ntasks)], cp.int64)
    tPB = cp.array([B[i].data.ptr for i in range(ntasks)], cp.int64)
    for name, BM, BN, TH, smem_b in s1_configs:
        fn = mod.get_function(name)
        fn.max_dynamic_shared_size_bytes = smem_b
        nm = (M + BM - 1) // BM; nn = (N + BN - 1) // BN
        tt = np.repeat(np.arange(ntasks, dtype=np.int32), nm * nn)
        loc = np.tile(np.arange(nm * nn, dtype=np.int32), ntasks)
        tm0 = cp.asarray((loc // nn) * BM, cp.int32)
        tn0 = cp.asarray((loc % nn) * BN, cp.int32)
        tt_g = cp.asarray(tt)
        C = cp.zeros((ntasks, M, N), dtype=cp.float64)
        tPC = cp.array([C[i].data.ptr for i in range(ntasks)], cp.int64)
        nt = len(tt)
        args = (np.int32(nt), tt_g, tm0, tn0, tm, tn, tk, tlda, tldb, tldb, tPA, tPB, tPC)
        fn((nt,), (TH,), args, shared_mem=smem_b)
        cp.cuda.runtime.deviceSynchronize()
        err = float(np.abs(cp.asnumpy(C[0]) - ref0_np).max() / np.abs(ref0_np).max())
        ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
        ev0.record()
        for _ in range(10):
            fn((nt,), (TH,), args, shared_mem=smem_b)
        ev1.record(); ev1.synchronize()
        ms = cp.cuda.get_elapsed_time(ev0, ev1) / 10.0
        tf = (2.0 * M * N * K * ntasks / 1e12) / (ms / 1e3)
        print(f"  {name:18s}: {tf:6.2f} TF/s ({ms:6.2f} ms) rel_err={err:.2e}")
