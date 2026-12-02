#!/usr/bin/env python3
"""Variants of the stored product kernel (real, compact 8-bit codes) on kagome 3 x 4 (one H100):
  orig        the engine's spmv (8 lanes per row, one entry per lane per iteration, VT from global memory)
  sh          VT in shared memory
  uU          VT in shared memory, U entries per lane per iteration with all loads issued first (U = 2, 4, 8)
Same order of additions per lane as orig, so the results should agree bit for bit.  Each variant also runs with the
column indices masked to 2^18 (x reads L2-resident) to separate the x-gather cost from the rest."""
import sys, os, json, time
import numpy as np, cupy as cp
import edc_lattices as L, edc_sub as es

sync = cp.cuda.Stream.null.synchronize


def timeit(f, n=10):
    f(); sync(); ts = []
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
    return round(1e3 * float(np.median(ts)), 3)


def kernel(U, shared=True):
    vt = 'sv' if shared else 'VT'
    load = '\n'.join(f'        unsigned j{u} = JJ[e + {8*u}]; unsigned char m{u} = MM[e + {8*u}];' for u in range(U))
    gx = '\n'.join(f'        double x{u} = x[j{u}]; double v{u} = {vt}[m{u}];' for u in range(U))
    add = ' '.join(f'acc += v{u} * x{u};' for u in range(U))
    return rf'''
extern "C" __global__ void k(const double* __restrict__ x, double* __restrict__ y, long long n, int accumulate,
        const unsigned long long* __restrict__ RP, const unsigned* __restrict__ JJ, const unsigned char* __restrict__ MM,
        const double* __restrict__ DG, const unsigned short* __restrict__ STR, const double* __restrict__ VT, int nvt) {{
    extern __shared__ double sv[];
    for (int q = threadIdx.x; q < nvt; q += blockDim.x) sv[q] = VT[q];
    __syncthreads();
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long i = t >> 3; int lane = (int)(t & 7); double acc = 0.0;
    if (i < n) {{
      unsigned long long e = RP[i] + lane, ee = RP[i + 1];
      for (; e + {8*(U-1)} < ee; e += {8*U}) {{
{load}
{gx}
        {add}
      }}
      for (; e < ee; e += 8) acc += {vt}[MM[e]] * x[JJ[e]];
    }}
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 8);
    if (lane == 0 && i < n) {{ double r = DG[i] * x[i] + acc / sqrt((double)STR[i]); y[i] = accumulate ? y[i] + r : r; }}
}}'''


cl = L.LatticeCluster('kagome', (3, 0), (0, 4))
e = es.SubEngine(cl.heisenberg(1.0), 18, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored='auto')
st = e._st; n = e.dim; blk = e.block
assert st['compact'] and st['MM'].dtype == np.uint8 and e.real, (st['compact'], st['MM'].dtype)
VT = st['VT']; nvt = int(VT.size)
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); y0 = cp.empty_like(x); y1 = cp.empty_like(x)
e.matvec(x, y0)
out = dict(nnz=int(e.stored_nnz), nvt=nvt, block=blk)
JJ = st['JJ']; JJm = cp.bitwise_and(JJ, np.uint32((1 << 18) - 1))
out['orig'] = dict(ms=timeit(lambda: e.matvec(x, y1)))
st['JJ'] = JJm; out['orig']['l2_ms'] = timeit(lambda: e.matvec(x, y1)); st['JJ'] = JJ
for name, U, sh in (('sh', 1, True), ('u2', 2, True), ('u4', 4, True), ('u8', 8, True), ('u4_global_VT', 4, False)):
    k = cp.RawKernel(kernel(U, sh), 'k')
    run = lambda J: k(((8 * n + blk - 1) // blk,), (blk,), (x, y1, np.int64(n), np.int32(0), st['RP'], J, st['MM'], st['DG'], st['STR'], VT, np.int32(nvt)),
                      shared_mem=8 * nvt)
    run(JJ); sync()
    r = dict(max_abs_diff=float(cp.abs(y1 - y0).max()), bitwise_equal=bool(cp.all(y1 == y0)))
    r['ms'] = timeit(lambda: run(JJ)); r['l2_ms'] = timeit(lambda: run(JJm))
    out[name] = r; print(name, r, flush=True)
print('JSON', json.dumps(out), flush=True)
