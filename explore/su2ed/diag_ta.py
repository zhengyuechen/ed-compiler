#!/usr/bin/env python3
"""Diagnosis of transpose_a (stage-2 ta=1 GEMMs rewritten as ta=0 on A^T copies): for every rewritten GEMM, compare
op(A) read through the original pointer with op(A) read through the new pointer (all m x k entries for a sample of
GEMMs, one random entry for all), then the product of a transpose_a engine against a plain engine in one process.

    python explore/su2ed/diag_ta.py A1x A1y A2x A2y S"""
import sys, json, time, ctypes
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
rec = []
orig = C.SU2CPU._to_nn


def spy(self, c):
    sel = np.flatnonzero(c['ta'] == 1)
    before = dict(A=c['A'][sel].copy(), lda=c['lda'][sel].copy(), m=c['m'][sel].copy(), k=c['k'][sel].copy())
    c = orig(self, c)
    rec.append(dict(before, A2=c['A'][sel].copy(), lda2=c['lda'][sel].copy(), ta2=c['ta'][sel].copy()))
    return c


C.SU2CPU._to_nn = spy
C.SU2CPU.transpose_a = True
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); print('setup', round(time.time() - t0, 1), flush=True)
A = np.concatenate([r['A'] for r in rec]); lda = np.concatenate([r['lda'] for r in rec]); m = np.concatenate([r['m'] for r in rec])
k = np.concatenate([r['k'] for r in rec]); A2_ = np.concatenate([r['A2'] for r in rec]); lda2 = np.concatenate([r['lda2'] for r in rec])
ta2 = np.concatenate([r['ta2'] for r in rec])
conv = ta2 == 0
print(json.dumps(dict(ta1=int(len(A)), rewritten=int(conv.sum()), not_rewritten=int((~conv).sum()))), flush=True)
rd = lambda addr: ctypes.c_double.from_address(int(addr)).value
rng = np.random.default_rng(0)
bad = 0; worst = []
for i in np.flatnonzero(conv):
    p = int(rng.integers(m[i])); q = int(rng.integers(k[i]))
    v1 = rd(A[i] + (q + p * lda[i]) * 8)          # ta=1: op(A)(p,q) = A[q + p lda]
    v2 = rd(A2_[i] + (p + q * lda2[i]) * 8)       # ta=0: op(A)(p,q) = A[p + q lda]
    if v1 != v2:
        bad += 1
        if len(worst) < 5:
            worst.append(dict(i=int(i), m=int(m[i]), k=int(k[i]), lda=int(lda[i]), lda2=int(lda2[i]), p=p, q=q, v1=v1, v2=v2))
print(json.dumps(dict(random_entry_mismatches=bad, examples=worst)), flush=True)
# full check of the 2000 largest (strided views on the raw memory)
from numpy.lib.stride_tricks import as_strided
def view(addr, n_elems, shape, strides):
    buf = (ctypes.c_double * int(n_elems)).from_address(int(addr))
    return as_strided(np.frombuffer(buf, np.float64), shape=shape, strides=strides)
for i in np.flatnonzero(conv)[np.argsort(-(m[conv] * k[conv]))][:2000]:
    mi, ki = int(m[i]), int(k[i])
    o1 = view(A[i], (mi - 1) * lda[i] + ki, (mi, ki), (int(lda[i]) * 8, 8))
    o2 = view(A2_[i], (ki - 1) * lda2[i] + mi, (mi, ki), (8, int(lda2[i]) * 8))
    if not np.array_equal(o1, o2):
        bad += 1
print(json.dumps(dict(after_full_check_of_largest=bad)), flush=True)
# products: transpose_a engine vs plain engine, same x
C.SU2CPU._to_nn = orig; C.SU2CPU.transpose_a = False
F = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
print('same dim', E.dim == F.dim, 'same blocks', [b[0] for b in E.host.blocks[:3]] == [b[0] for b in F.host.blocks[:3]], flush=True)
x = F.random(1); y1 = np.empty(F.dim); y2 = np.empty(F.dim)
F.matvec(x, y1); E.matvec(x, y2)
print(json.dumps(dict(rel_diff=float(np.abs(y1 - y2).max() / np.abs(y1).max()))), flush=True)
# which output blocks differ
d = np.abs(y1 - y2); offs = F.boff; dims = [int(np.prod(sh)) for _, sh, _ in F.host.blocks]
badb = [(i, F.host.blocks[i][0], float(d[offs[i]:offs[i] + dims[i]].max())) for i in range(len(dims)) if dims[i] and d[offs[i]:offs[i] + dims[i]].max() > 1e-12 * np.abs(y1).max()]
print('blocks differing', len(badb), 'of', len(dims), badb[:5], flush=True)
