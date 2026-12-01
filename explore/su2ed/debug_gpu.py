#!/usr/bin/env python3
"""Localise the GPU product error: (1) grouped GEMM with transa = T against cupy; (2) relayout round trip; (3) the product
of one pair only, GPU against the prototype restricted to that pair."""
import numpy as np, cupy as cp
import grouped_gemm as gg
import su2ed_gpu as G
import su2ed_proto as S

rng = np.random.default_rng(0)
# (1) op(A) = A^T with A stored row-major inside a bigger matrix (ld > k)
M, N, K, ld = 5, 7, 4, 9
big = cp.asarray(rng.standard_normal((M, ld)))          # row-major M x ld; the block is big[:, 2:2+K]
Bm = cp.asarray(rng.standard_normal((N, K)))             # C-order N x K = column-major K x N, ld K
C = cp.zeros((N, M))                                    # C-order N x M = column-major M x N, ld M
g = dict(m=M, n=N, k=K, lda=ld, ldb=K, ldc=M, alpha=1.0, beta=0.0, ta=1, tb=0,
         A=[big.data.ptr + 2 * 8], B=[Bm.data.ptr], C=[C.data.ptr])
gg.run(gg.prepare([g], gg.CUDA_R_64F)); cp.cuda.runtime.deviceSynchronize()
ref = (big[:, 2:2 + K] @ Bm.T).T
print('(1) transa=T grouped GEMM error', float(cp.abs(C - ref).max()))

E = G.SU2GPU((2, 0), (0, 2), K=0)
x = cp.asarray(rng.standard_normal(E.dim))
# (2) relayout round trip
for pair in G.PAIRS:
    E.xl.fill(0); E._relayout(x, E.xl, pair, 0)
    y = cp.zeros_like(x); E._relayout(E.xl, y, pair, 1)
    print('(2) relayout round trip', pair, float(cp.abs(y - x).max()))
# (3) per pair
H = E.host
for pair in G.PAIRS:
    y = cp.zeros_like(x)
    cur = None
    for p, c1, c2 in E.exe:
        if p != pair:
            continue
        if cur is None:
            E._relayout(x, E.xl, pair, 0); E.yl.fill(0); cur = 1
        gg.run(c1)
        for c in c2:
            gg.run(c)
    E._relayout(E.yl, y, pair, 1)
    keep = H.coef
    H.coef = {pair: keep[pair]}
    yr = H.matvec(cp.asnumpy(x))
    H.coef = keep
    print('(3) pair', pair, 'GPU vs prototype', float(np.abs(cp.asnumpy(y) - yr).max()), 'norm', float(np.abs(yr).max()))
