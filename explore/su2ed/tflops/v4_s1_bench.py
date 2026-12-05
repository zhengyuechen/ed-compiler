import os, re, subprocess, tempfile, numpy as np, cupy as cp
import su2ed_kernels as SK

SRC = r"""
#include <cuda_runtime.h>
typedef long long i64;
#define SWZ(r, k) ((r) * 16 + ((k) ^ (((r) & 3) << 2)))

__device__ __forceinline__ void mma_m16n8k16_f64(double* d, const double* a, const double* b, const double* c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {%0,%1,%2,%3},{%4,%5,%6,%7,%8,%9,%10,%11},{%12,%13,%14,%15},{%16,%17,%18,%19};\n"
        : "=d"(d[0]), "=d"(d[1]), "=d"(d[2]), "=d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(a[4]), "d"(a[5]), "d"(a[6]), "d"(a[7]),
          "d"(b[0]), "d"(b[1]), "d"(b[2]), "d"(b[3]), "d"(c[0]), "d"(c[1]), "d"(c[2]), "d"(c[3]));
}
__device__ __forceinline__ void cp_async_8B(double* dst, const double* src, bool pred) {
    unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p cp.async.ca.shared.global [%0], [%1], 8;\n @!p st.shared.b64 [%0], 0;\n}\n" :: "r"(sa), "l"(src), "r"((int)pred));
}
__device__ __forceinline__ void cp_async_8B_fast(double* dst, const double* src) {
    unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa), "l"(src));
}
__device__ __forceinline__ void cp_async_16B_fast(double* dst, const double* src) {
    unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait();
template <> __device__ __forceinline__ void cp_async_wait<0>() { asm volatile("cp.async.wait_group 0;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<1>() { asm volatile("cp.async.wait_group 1;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<2>() { asm volatile("cp.async.wait_group 2;\n" ::); }
template <> __device__ __forceinline__ void cp_async_wait<3>() { asm volatile("cp.async.wait_group 3;\n" ::); }

template <int WM, int BN, int STAGES, bool VEC16>
__device__ __forceinline__ void s1_impl(
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0,
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk,
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc,
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC)
{
    constexpr int BM = 16 * WM;
    constexpr int A_STR = BM * 16, B_STR = BN * 16;
    constexpr int THREADS = 64 * WM, N_ITERS = BN / 16, NW_COLS = BN / 2;
    constexpr int K_SHIFT = 7, C_MASK = 127;

    int tile = blockIdx.x;
    if (tile >= ntiles) return;
    int task = tile_task[tile];
    int m = tm[task], n = tn[task], K = tk[task], lda = tlda[task], ldb = tldb[task];
    int m0 = tile_m0[tile], n0 = tile_n0[tile];
    const double* A = (const double*)tPA[task];
    const double* B = (const double*)tPB[task];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int mw = warp >> 1, nw = warp & 1, g = lane >> 2, t = lane & 3;
    extern __shared__ double smem[];
    double* As = smem; double* Bs = smem + STAGES * A_STR;

    double acc[N_ITERS][4];
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++) for (int i = 0; i < 4; i++) acc[ni][i] = 0.0;

    bool full_mn = (m0 + BM <= m && n0 + BN <= n);
    bool al16 = VEC16 && full_mn && ((lda & 1) == 0) && ((ldb & 1) == 0) && ((((i64)A) & 15) == 0) && ((((i64)B) & 15) == 0);
    auto ld = [&](int wr, int k0) {
        double* As_b = As + wr * A_STR; double* Bs_b = Bs + wr * B_STR;
        if (full_mn && k0 + 16 <= K) {
            if (al16) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    int idx = tid + e * THREADS;
                    if (idx < (BM * 8)) {
                        int rr = idx >> 3, kk = (idx & 7) << 1;
                        cp_async_16B_fast(&As_b[SWZ(rr, kk)], &A[(i64)(m0 + rr) * lda + (k0 + kk)]);
                    }
                }
                #pragma unroll
                for (int idx = tid; idx < (BN * 8); idx += THREADS) {
                    int k_b = idx >> 6, c_b = (idx & 63) << 1;
                    cp_async_16B_fast(&Bs_b[SWZ(c_b, k_b)], &B[(i64)(k0 + k_b) * ldb + (n0 + c_b)]);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int idx = tid + e * THREADS; int rr = idx >> 4, kk = idx & 15;
                    cp_async_8B_fast(&As_b[SWZ(rr, kk)], &A[(i64)(m0 + rr) * lda + (k0 + kk)]);
                }
                #pragma unroll
                for (int idx = tid; idx < BN * 16; idx += THREADS) {
                    int k_b = idx >> 7, c_b = idx & 127;
                    cp_async_8B_fast(&Bs_b[SWZ(c_b, k_b)], &B[(i64)(k0 + k_b) * ldb + (n0 + c_b)]);
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int idx = tid + e * THREADS; int rr = idx >> 4, kk = idx & 15;
                int gr = m0 + rr, gk = k0 + kk; bool pa = (gr < m && gk < K);
                cp_async_8B(&As_b[SWZ(rr, kk)], pa ? &A[(i64)gr * lda + gk] : A, pa);
            }
            #pragma unroll
            for (int idx = tid; idx < BN * 16; idx += THREADS) {
                int k_b = idx >> 7, c_b = idx & 127; int gc = n0 + c_b, gkb = k0 + k_b; bool pb = (gkb < K && gc < n);
                cp_async_8B(&Bs_b[SWZ(c_b, k_b)], pb ? &B[(i64)gkb * ldb + gc] : B, pb);
            }
        }
    };

    if (K > 0) {
        int k_ld = 0, wr = 0;
        #pragma unroll
        for (int s = 0; s < STAGES - 1; s++) {
            if (k_ld < K) { ld(wr, k_ld); cp_async_commit(); wr = (wr + 1) % STAGES; k_ld += 16; }
        }
        int rd = 0;
        for (int k0 = 0; k0 < K; k0 += 16) {
            if (k_ld < K) { ld(wr, k_ld); cp_async_commit(); wr = (wr + 1) % STAGES; k_ld += 16; cp_async_wait<STAGES - 1>(); }
            else cp_async_wait<0>();
            __syncthreads();
            double* Ab = As + rd * A_STR; double* Bb = Bs + rd * B_STR;
            int rb = mw * 16; double a[8];
            #pragma unroll
            for (int p = 0; p < 4; p++) { a[2*p] = Ab[SWZ(rb+g, t+4*p)]; a[2*p+1] = Ab[SWZ(rb+g+8, t+4*p)]; }
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ni++) {
                int cb = nw * NW_COLS + ni * 8; double b[4];
                #pragma unroll
                for (int p = 0; p < 4; p++) b[p] = Bb[SWZ(cb+g, t+4*p)];
                mma_m16n8k16_f64(acc[ni], a, b, acc[ni]);
            }
            __syncthreads(); rd = (rd + 1) % STAGES;
        }
    }
    int ldc = tldc[task]; double* C = (double*)tPC[task]; double* Cs = smem;
    int r0 = mw * 16 + g, r1 = mw * 16 + g + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ni++) {
        int c0 = nw * NW_COLS + ni * 8 + 2 * t;
        Cs[r0*BN + c0] = acc[ni][0]; Cs[r0*BN + c0 + 1] = acc[ni][1];
        Cs[r1*BN + c0] = acc[ni][2]; Cs[r1*BN + c0 + 1] = acc[ni][3];
    }
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        int rr = idx >> K_SHIFT, cc = idx & C_MASK;
        if (m0 + rr < m && n0 + cc < n) C[(i64)(m0 + rr) * ldc + (n0 + cc)] = Cs[idx];
    }
}

#define DEF_S1(NAME, WM, TH, MB, ST, V16) \
extern "C" __global__ __launch_bounds__(TH, MB) void NAME( \
    int ntiles, const int* __restrict__ tile_task, const int* __restrict__ tile_m0, const int* __restrict__ tile_n0, \
    const int* __restrict__ tm, const int* __restrict__ tn, const int* __restrict__ tk, \
    const int* __restrict__ tlda, const int* __restrict__ tldb, const int* __restrict__ tldc, \
    const i64* __restrict__ tPA, const i64* __restrict__ tPB, const i64* __restrict__ tPC) \
{ s1_impl<WM, 128, ST, V16>(ntiles, tile_task, tile_m0, tile_n0, tm, tn, tk, tlda, tldb, tldc, tPA, tPB, tPC); }

DEF_S1(s1_w3_s3, 3, 192, 2, 3, false)
DEF_S1(s1_w3_s4, 3, 192, 2, 4, false)
DEF_S1(s1_w3_s4_v16, 3, 192, 2, 4, true)
DEF_S1(s1_w4_s3_b1, 4, 256, 1, 3, false)
DEF_S1(s1_w4_s2_b2, 4, 256, 2, 2, false)
DEF_S1(s1_w4_s4_b1, 4, 256, 1, 4, false)
DEF_S1(s1_w5_s3_b1, 5, 320, 1, 3, false)
"""

nvcc = SK._find_nvcc()
cd = os.environ["CUPY_CACHE_DIR"]
cu = os.path.join(cd, f"v4_s1_{os.getpid()}.cu")
cb = os.path.join(cd, f"v4_s1_{os.getpid()}.cubin")
open(cu, "w").write(SRC)
r = subprocess.run([nvcc, "-arch=sm_90", "--cubin", "-O3", "-Xptxas", "-v", cu, "-o", cb], capture_output=True, text=True)
print(r.stderr)
assert r.returncode == 0
mod = cp.RawModule(path=cb)

def bench(M, N, K, rep, kname, bm, st):
    sm = max(st * (bm + 128) * 16 * 8, bm * 128 * 8)
    fn = mod.get_function(kname)
    fn.max_dynamic_shared_size_bytes = sm
    A = cp.ones((M, K), dtype=cp.float64)
    B = cp.ones((K, N), dtype=cp.float64)
    C = cp.zeros((rep, M, N), dtype=cp.float64)
    nm = (M + bm - 1) // bm; nn = (N + 127) // 128
    tot_t = rep * nm * nn
    tt = cp.asarray(np.repeat(np.arange(rep, dtype=np.int32), nm * nn))
    loc = np.tile(np.arange(nm * nn, dtype=np.int32), rep)
    tm0 = cp.asarray(((loc // nn) * bm).astype(np.int32))
    tn0 = cp.asarray(((loc % nn) * 128).astype(np.int32))
    tm = cp.full((rep,), M, dtype=cp.int32); tn = cp.full((rep,), N, dtype=cp.int32); tk = cp.full((rep,), K, dtype=cp.int32)
    tPA = cp.full((rep,), int(A.data.ptr), dtype=cp.int64)
    tPB = cp.full((rep,), int(B.data.ptr), dtype=cp.int64)
    tPC = cp.asarray(np.array([int(C.data.ptr) + i * M * N * 8 for i in range(rep)], dtype=np.int64))
    args = (np.int32(tot_t), tt, tm0, tn0, tm, tn, tk, tk, tn, tn, tPA, tPB, tPC)
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(3): fn((tot_t,), (4*bm,), args, shared_mem=sm)
    ts = []
    for _ in range(7):
        e0.record(); fn((tot_t,), (4*bm,), args, shared_mem=sm); e1.record(); e1.synchronize()
        ts.append(cp.cuda.get_elapsed_time(e0, e1))
    med = float(np.median(ts))
    tf = 2.0 * rep * M * N * K / (med * 1e-3) / 1e12
    print(f"({M}x{N}x{K}, rep={rep}) {kname:14s}: {med:.3f} ms = {tf:.2f} TF/s", flush=True)

for M, N, K, rep in ((74, 5180, 73, 16), (44, 5180, 44, 16), (224, 48832, 224, 4)):
    for kname, bm, st in (("s1_w3_s3", 48, 3), ("s1_w3_s4", 48, 4), ("s1_w3_s4_v16", 48, 4),
                          ("s1_w4_s3_b1", 64, 3), ("s1_w4_s2_b2", 64, 2), ("s1_w4_s4_b1", 64, 4), ("s1_w5_s3_b1", 80, 3)):
        bench(M, N, K, rep, kname, bm, st)
