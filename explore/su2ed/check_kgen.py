#!/usr/bin/env python3
"""Generated shape-specialised kernels against NumPy: every family-2 (m, k constant) and family-1 (n, k constant) class
of a list covering vector remainders, with leading dimensions larger than the matrices, alpha random, beta 0 / 1 / 0.5,
run-time dimensions 1, 3, 4, 5, 8, 37.  Column-major C = al A B + be C."""
import ctypes
import numpy as np
import su2ed_cpu as C

classes = [(2, M, K) for M in (1, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 48) for K in (1, 2, 5, 8, 13)] + \
          [(2, M, K) for M in (44, 47, 56, 69, 73, 74, 80) for K in (3, 44, 73, 80)] + \
          [(1, N, K) for N in (1, 2, 3, 6, 9, 12, 13, 16, 24, 26, 28, 44, 73, 80) for K in (1, 3, 8, 17, 48, 73)]
lib = C._klib(C._gen_kernels(classes))
rng = np.random.default_rng(0)
worst = 0.0; count = 0
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
for kid, (fam, a, b) in enumerate(classes):
    for rt in (1, 3, 4, 5, 8, 9, 15, 16, 17, 25, 37):
        m, n, k = (a, rt, b) if fam == 2 else (rt, a, b)
        lda, ldb, ldc = m + 3, k + 2, m + 5
        A = rng.standard_normal((k, lda)); B = rng.standard_normal((n, ldb)); Cm = rng.standard_normal((n, ldc))
        for be in (0.0, 1.0, 0.5):
            al = float(rng.standard_normal())
            ref = al * (A[:, :m].T @ B[:, :k].T) + (be * Cm[:, :m].T if be else 0.0)     # m x n
            out = Cm.copy()
            lib.kcall(kid, m, n, k, al, P(A), lda, P(B), ldb, be, P(out), ldc, 1, 0)
            got = out[:, :m].T
            err = np.abs(got - ref).max() / max(1.0, np.abs(ref).max())
            pad = np.abs(out[:, m:] - Cm[:, m:]).max() if ldc > m else 0.0                 # rows beyond m untouched
            worst = max(worst, err, pad); count += 1
            assert err < 1e-13 and pad == 0.0, (fam, a, b, rt, be, err, pad)
# column groups (family 2): ng groups of n columns starting gs columns apart; columns between groups untouched
for kid, (fam, a, b) in enumerate(classes):
    if fam != 2:
        continue
    for rt, ng in ((1, 4), (3, 3), (9, 2)):
        m, n, k = a, rt, b
        gs = n + 2; ncol = (ng - 1) * gs + n
        lda, ldb, ldc = m + 3, k + 2, m + 5
        A = rng.standard_normal((k, lda)); B = rng.standard_normal((ncol, ldb)); Cm = rng.standard_normal((ncol, ldc))
        al, be = float(rng.standard_normal()), 1.0
        out = Cm.copy()
        lib.kcall(kid, m, n, k, al, P(A), lda, P(B), ldb, be, P(out), ldc, ng, gs)
        ref = Cm.copy()
        for g in range(ng):
            cols = slice(g * gs, g * gs + n)
            ref[cols, :m] = (al * (A[:, :m].T @ B[cols, :k].T) + Cm[cols, :m].T).T
        err = np.abs(out - ref).max() / max(1.0, np.abs(ref).max())
        worst = max(worst, err); count += 1
        assert err < 1e-13, (a, b, rt, ng, err)
print(f'check_kgen: {len(classes)} kernels, {count} cases, worst {worst:.1e}: ok', flush=True)
