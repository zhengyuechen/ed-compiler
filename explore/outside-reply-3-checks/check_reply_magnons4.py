"""Zero modes of H - 4*eps1 in the four-magnon sector, by a Chebyshev-filtered random block (cannot miss degenerate copies
as long as the block is larger than the degeneracy)."""
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, sys.argv[1]); from check_reply_counts_lib import cluster
from check_reply_magnons_lib import sector
rng = np.random.default_rng(1)
for name, M in (("(2,2),(-2,4) C6v cluster", ((2, 2), (-2, 4))), ("3x4 cells", ((3, 0), (0, 4)))):
    t0 = time.time()
    sites, idx, bonds, perms, canon, pts = cluster(M); EF = 0.25*len(bonds)
    H = sector(36, bonds, 4); D = H.shape[0]; A = (H - (EF-12.0)*sp.identity(D)).tocsr()
    b = sla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]*1.01; a = 0.002; nb = 40; m = 1100
    c, e = (b+a)/2, (b-a)/2
    X0 = np.linalg.qr(rng.standard_normal((D, nb)))[0]; X1 = (A@X0 - c*X0)/e
    for k in range(2, m+1):
        X0, X1 = X1, 2*(A@X1 - c*X1)/e - X0
        if k % 100 == 0:
            s = np.linalg.norm(X1); X0 /= s; X1 /= s
    Q = np.linalg.qr(X1)[0]; w = np.linalg.eigvalsh(Q.T@(A@Q))
    print(f"{name}: dim {D}, block {nb}, degree {m}: Ritz values below 1e-7: {int(np.sum(w < 1e-7))}; lowest twelve {np.round(w[:12], 6)} ({time.time()-t0:.0f} s)", flush=True)
