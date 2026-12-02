#!/usr/bin/env python3
"""Shape statistics of the CPU back end's plan (defaults: fused steps, transposed reduced matrices, so every GEMM is NN):
flops and counts per (m, n, k) class, the top classes and their cumulative flop share, the flop share by each dimension
alone, and the share of flops in GEMMs above the inline threshold (BLAS).  Plan only (one warm product to build the fused
tasks is not needed).

    python explore/su2ed/cpu_shapes.py A1x A1y A2x A2y S [top]"""
import sys, json, time
from collections import defaultdict
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
TOP = int(a[5]) if len(a) > 5 else 40
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); setup = time.time() - t0
cs = [c1 for _, c1, _ in E.exe] + [c for _, _, c2 in E.exe for c in c2]
cat = lambda key: np.concatenate([c[key] for c in cs if c['n']])
m, n, k, ta, tb = cat('m'), cat('nn'), cat('k'), cat('ta'), cat('tb')
st = np.concatenate([np.full(c['n'], i < len(E.exe)) for i, c in enumerate(cs) if c['n']])      # True: stage 1
fl = 2.0 * m * n * k
tot = fl.sum()
key = (m * 1_000_003 + n) * 1_000_003 + k
u, inv = np.unique(key, return_inverse=True)
cf = np.bincount(inv, weights=fl); cc = np.bincount(inv)
o = np.argsort(-cf)
rows, cum = [], 0.0
for i in o[:TOP]:
    j = np.flatnonzero(inv == i)[0]
    cum += cf[i]
    rows.append(dict(m=int(m[j]), n=int(n[j]), k=int(k[j]), count=int(cc[i]), gflop=round(cf[i] / 1e9, 3), share=round(cf[i] / tot, 4), cum=round(cum / tot, 4)))
def by(dim):
    d = defaultdict(float)
    for v, f in zip(*np.unique(dim, return_inverse=False, return_counts=False), ) if False else []:
        pass
    vals, iv = np.unique(dim, return_inverse=True)
    w = np.bincount(iv, weights=fl)
    oo = np.argsort(-w)[:12]
    return [(int(vals[i]), round(w[i] / tot, 4)) for i in oo]
big = m * n * k > E.small
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), setup_s=round(setup, 1), gemms=int(len(m)), classes=int(len(u)),
                      tflop=round(tot / 1e12, 4), forms=dict(nn=int(((ta == 0) & (tb == 0)).sum()), other=int(((ta != 0) | (tb != 0)).sum())),
                      stage1_flop_share=round(fl[st].sum() / tot, 4), blas_flop_share=round(fl[big].sum() / tot, 4), blas_gemms=int(big.sum()),
                      classes_for_50=int(np.searchsorted(np.cumsum(cf[o]) / tot, 0.5) + 1),
                      classes_for_80=int(np.searchsorted(np.cumsum(cf[o]) / tot, 0.8) + 1),
                      classes_for_95=int(np.searchsorted(np.cumsum(cf[o]) / tot, 0.95) + 1),
                      by_m=by(m), by_n=by(n), by_k=by(k), top=rows)), flush=True)
