#!/usr/bin/env python3
"""Where the 36 ms of the stored product go (kagome 3 x 4, 189,090,447 states, one H100), without hardware counters:
  stream     a kernel that only reads the stored arrays (RP, JJ, MM) once: the bandwidth floor of the entries;
  copy       device-to-device copy of 4 GB: the achievable bandwidth;
  l2gather   the stored product with every column index masked to 2^18 (x reads from a 2 MB window, L2-resident):
             same instructions and entry stream, no DRAM misses on x;
  real       the stored product.
real - l2gather = cost of the random reads of x; l2gather - stream = everything else beyond streaming the entries."""
import sys, os, json, time
import numpy as np, cupy as cp
import edc_lattices as L, edc_sub as es

sync = cp.cuda.Stream.null.synchronize


def timeit(f, n=10):
    f(); sync(); ts = []
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), float(min(ts))


STREAM = cp.RawKernel(r'''
extern "C" __global__ void rd(const uint4* __restrict__ a, long long n, unsigned long long* out) {
    unsigned int acc = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint4 v = a[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) atomicAdd(out, 1ull);
}''', 'rd')
out = dict()
cl = L.LatticeCluster('kagome', (3, 0), (0, 4))
e = es.SubEngine(cl.heisenberg(1.0), 18, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored='auto')
st = e._st; n = e.dim
out.update(dim=int(n), nnz=int(e.stored_nnz), entry_bytes=int(e.stored_format), stored_bytes=int(e.stored_bytes))
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); y = cp.empty_like(x)
out['real_ms'] = [1e3 * v for v in timeit(lambda: e.matvec(x, y))]
flag = cp.zeros(1, cp.uint64)
def stream():
    tot = 0
    for arr in (st['RP'], st['JJ'], st['MM']):
        m = arr.nbytes // 16
        STREAM((2048,), (512,), (arr, np.int64(m), flag)); tot += m * 16
    return tot
out['stream_bytes'] = stream()
out['stream_ms'] = [1e3 * v for v in timeit(stream)]
a4 = cp.empty(2**29, cp.float64); b4 = cp.empty_like(a4)
out['copy_GBps'] = 2 * a4.nbytes / timeit(lambda: b4.__setitem__(slice(None), a4))[0] / 1e9
del a4, b4; cp.get_default_memory_pool().free_all_blocks()
out['stream_GBps'] = out['stream_bytes'] / (out['stream_ms'][0] / 1e3) / 1e9
JJ = st['JJ']; free = cp.cuda.runtime.memGetInfo()[0]
if free > JJ.nbytes + (1 << 30):
    JJ2 = cp.bitwise_and(JJ, np.uint32((1 << 18) - 1)); st['JJ'] = JJ2
    out['l2gather_ms'] = [1e3 * v for v in timeit(lambda: e.matvec(x, y))]
    st['JJ'] = JJ; del JJ2
else:
    out['l2gather_ms'] = None; out['note'] = f'not enough memory for a masked copy of JJ ({free / 1e9:.1f} GB free)'
print('JSON', json.dumps(out), flush=True)
