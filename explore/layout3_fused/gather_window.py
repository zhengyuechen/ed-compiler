#!/usr/bin/env python3
"""The engine's stored product on kagome 3 x 4 with the column indices replaced, to find which level of the memory
hierarchy the 7.0e9 x reads are bound by: masks 2^10 (8 KB, L1), 2^14, 2^18 (2 MB, L2), 2^22 (32 MB, L2), 2^26 (512 MB,
DRAM), the real columns, and 'row' (every entry of row i reads x[i]: the same sector for the 8 lanes of a row)."""
import json, time
import numpy as np, cupy as cp
import edc_lattices as L, edc_sub as es

sync = cp.cuda.Stream.null.synchronize


def timeit(f, n=8):
    f(); sync(); ts = []
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
    return round(1e3 * float(np.median(ts)), 3)


ROW = cp.RawKernel(r'''
extern "C" __global__ void rowid(const unsigned long long* RP, unsigned* J, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    for (unsigned long long e = RP[i]; e < RP[i + 1]; e++) J[e] = (unsigned)i;
}''', 'rowid')
cl = L.LatticeCluster('kagome', (3, 0), (0, 4))
e = es.SubEngine(cl.heisenberg(1.0), 18, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored='auto')
st = e._st; n = e.dim
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); y = cp.empty_like(x)
JJ = st['JJ']; Jm = cp.empty_like(JJ); out = {}
out['real'] = timeit(lambda: e.matvec(x, y))
for b in (10, 14, 18, 22, 26):
    cp.bitwise_and(JJ, np.uint32((1 << b) - 1), out=Jm); st['JJ'] = Jm
    out[f'mask_2^{b}'] = timeit(lambda: e.matvec(x, y)); st['JJ'] = JJ
ROW(((n + 255) // 256,), (256,), (st['RP'], Jm, np.int64(n))); st['JJ'] = Jm
out['row'] = timeit(lambda: e.matvec(x, y)); st['JJ'] = JJ
out['gathers'] = int(e.stored_nnz)
print('JSON', json.dumps(out), flush=True)
