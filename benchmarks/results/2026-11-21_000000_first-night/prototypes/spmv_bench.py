#!/usr/bin/env python3
"""ED-like sparse matrix-vector product: one process, then K concurrent single-thread processes.
Random complex CSR, 200k rows x 100 nonzeros (0.4 GB), larger than cache. Prints nonzeros per second."""
import sys, time, json, numpy as np, multiprocessing as mp
from scipy.sparse import csr_matrix
def work(args):
    seed, start_at = args
    dim, per = 200_000, 100
    rng = np.random.default_rng(seed); nnz = dim*per
    idx = rng.integers(0, dim, nnz, dtype=np.int32)
    data = rng.standard_normal(nnz)+1j*rng.standard_normal(nnz)
    h = csr_matrix((data, idx, np.arange(0, nnz+1, per, dtype=np.int32)), shape=(dim, dim))
    x = rng.standard_normal(dim)+0j
    h @ x
    while time.time() < start_at:
        time.sleep(0.01)
    t0 = time.perf_counter()
    for _ in range(20):
        h @ x
    return nnz*20/(time.perf_counter()-t0)
if __name__ == '__main__':
    out = {}
    for k in [int(a) for a in sys.argv[1:]] or [1, 8]:
        with mp.get_context('spawn').Pool(k) as pool:
            rates = pool.map(work, [(s, time.time()+30) for s in range(k)], chunksize=1)
        out[str(k)] = dict(per_process_nnz_per_s=float(np.median(rates)), total_nnz_per_s=float(np.sum(rates)))
    print(json.dumps(dict(spmv=out)))
