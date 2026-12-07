#!/usr/bin/env python3
"""edc.tridiag.eigh_full: equal to a dense solve, also on a Lanczos matrix that ran past convergence, and through the
stev fallback when stemr reports a failure."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
import scipy.linalg as sl
import edc.tridiag as T


def dense(d, e):
    return np.linalg.eigh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1))


def check(d, e, label):
    w, U = T.eigh_full(d, e); w0, _ = dense(d, e)
    A = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    err_w = np.abs(w - w0).max() / max(1.0, np.abs(w0).max())
    err_v = np.abs(A @ U - U * w).max() / max(1.0, np.abs(w0).max())
    orth = np.abs(U.T @ U - np.eye(len(d))).max()
    print(f'{label}: eigenvalues {err_w:.1e}, residual {err_v:.1e}, orthogonality {orth:.1e}')
    assert err_w < 1e-12 and err_v < 1e-12 and orth < 1e-12, label


rng = np.random.default_rng(7)
n = 200
check(rng.standard_normal(n), rng.standard_normal(n - 1), 'random')

# Lanczos on a small operator for more steps than its dimension allows: off-diagonals at round-off, repeated Ritz values
dim = 40
H = rng.standard_normal((dim, dim)); H = (H + H.T) / 2
v = rng.standard_normal(dim); v /= np.linalg.norm(v); vp = np.zeros(dim); b = 0.0; A_, B_ = [], []
for _ in range(n):
    w = H @ v - b * vp; a = v @ w; w -= a * v; b = np.linalg.norm(w); A_.append(a); B_.append(b)
    vp, v = v, w / b
check(np.array(A_), np.array(B_[:-1]), 'Lanczos past convergence')

# the fallback path: stemr reports a failure, stev answers
orig = T.eigh_tridiagonal
calls = []
def failing(d, e, **kw):
    calls.append(kw.get('lapack_driver', 'auto'))
    if kw.get('lapack_driver', 'auto') == 'auto':
        raise sl.LinAlgError('stemr (eigh_tridiagonal) did not converge (LAPACK info=22)')
    return orig(d, e, **kw)
T.eigh_tridiagonal = failing
try:
    check(rng.standard_normal(n), rng.standard_normal(n - 1), 'fallback to stev')
finally:
    T.eigh_tridiagonal = orig
assert calls == ['auto', 'stev'], calls
print('ok')
