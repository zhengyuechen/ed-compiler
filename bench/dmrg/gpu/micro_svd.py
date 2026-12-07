#!/usr/bin/env python3
"""What the blocks of the moves look like on problem B and what one host factorisation of such a block costs.
   micro_svd.py D            (run inside a GPU job; uses the GPU back end only to reach a realistic state quickly)
Prints the distribution of block shapes (rows R_j, columns D_j + sketch) over one sweep, then times numpy's SVD, QR,
eigh and Cholesky on representative shapes with 1 and with all threads."""
import sys, os, time, json
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np, edc.dmrg.layer as ed, edc.dmrg.gpu as eg

D = int(sys.argv[1]); lat = ed.kagome_cylinder(7, 3); model = ed.Model(lat); shapes = []; orig = np.linalg.svd; tsvd = [0.0]


def svd(a, *args, **kw):
    t = time.perf_counter(); r = orig(a, *args, **kw); dt = time.perf_counter() - t; shapes.append((a.shape[0], a.shape[1], dt)); return r


eng = eg.DMRGGPU(model, 30, 0)
for Dw, al in ((D//4, 1e-2), (D//2, 1e-2), (D, 1e-2), (D, 1e-2), (D, 1e-3)):
    eng.sweep(Dw, al, 3e-5)
np.linalg.svd = svd; eng.sweep(D, 1e-3, 3e-5); np.linalg.svd = orig
S = np.array(shapes); m, n, dt = S[:, 0], S[:, 1], S[:, 2]; tall = np.maximum(m, n); small = np.minimum(m, n)
print(f'one sweep at D = {D}: {len(S)} SVD calls, {dt.sum():.2f} s in all, {1e3*dt.mean():.2f} ms each on average; numpy config: {np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]}, '
      f'threads OMP={os.environ.get("OMP_NUM_THREADS")} OPENBLAS={os.environ.get("OPENBLAS_NUM_THREADS")}')
for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10**6)):
    sel = (small >= lo) & (small < hi)
    if sel.any():
        print(f'  smaller side {lo:3d}-{hi if hi < 10**6 else "":>3}: {sel.sum():5d} blocks, larger/smaller side median {np.median(tall[sel]/small[sel]):6.1f}, '
              f'time {dt[sel].sum():6.2f} s ({100*dt[sel].sum()/dt.sum():4.1f} %), {1e3*dt[sel].mean():7.3f} ms each')
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None
rng = np.random.default_rng(0)
def t(f, reps):
    f(); t0 = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t0)/reps*1e3
for th in (1, None):
    ctx = threadpool_limits(limits=th) if (threadpool_limits and th) else None
    print(f'host factorisations, threads = {th or "all"}' + ('' if threadpool_limits else ' (threadpoolctl missing: environment setting only)'))
    for R, k in ((1500, 24), (3000, 48), (6000, 96), (12000, 192), (200, 24), (400, 48), (800, 96), (1600, 192), (24, 24), (48, 48), (96, 96), (192, 192)):
        A = rng.standard_normal((R, k))*np.logspace(0, -5, k); G = A.T @ A; d = np.sqrt(np.diag(G)); Gs = G/np.outer(d, d); reps = 20 if R*k*k < 5e7 else 4
        print(f'  {R:5d} x {k:3d}: svd {t(lambda: orig(A, full_matrices=False), reps):8.3f} ms | qr {t(lambda: np.linalg.qr(A), reps):8.3f} | gram {t(lambda: A.T @ A, reps):7.3f} | '
              f'cholesky {t(lambda: np.linalg.cholesky(Gs), reps):6.3f} | eigh {t(lambda: np.linalg.eigh(Gs), reps):7.3f} | svd of k x k {t(lambda: orig(A[:k]), reps):7.3f}')
    if ctx is not None:
        ctx.__exit__(None, None, None)
