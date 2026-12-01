"""Count of n-magnon states at the saturation energy n*eps1 on 36-site kagome tori (nearest-neighbour Heisenberg)."""
import itertools, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, sys.argv[1]); from check_reply_counts_lib import cluster

def sector(N, bonds, n):
    states = list(itertools.combinations(range(N), n)); index = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []; diag = np.zeros(len(states))
    for a, s in enumerate(states):
        S = set(s)
        for i, j in bonds:
            di, dj = i in S, j in S
            if di == dj: diag[a] += 0.25
            else:
                diag[a] -= 0.25
                t = tuple(sorted((S - {i if di else j}) | {j if di else i}))
                rows.append(index[t]); cols.append(a); vals.append(0.5)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),)*2) + sp.diags(diag)
    return H

for name, M in (("(2,2),(-2,4) [C6v cluster]", ((2, 2), (-2, 4))), ("3x4 cells", ((3, 0), (0, 4))), ("2x6 cells", ((2, 0), (0, 6)))):
    sites, idx, bonds, perms, canon, pts = cluster(M); N = len(sites); EF = 0.25*len(bonds)
    e1 = np.linalg.eigvalsh(sector(N, bonds, 1).toarray()); eps = e1[0]-EF
    out = [f"{name}: N={N}, one magnon: eps1={eps:.6f}, degeneracy {int(np.sum(e1-e1[0] < 1e-9))}"]
    for n in (2, 3):
        e = np.linalg.eigvalsh(sector(N, bonds, n).toarray())
        out.append(f"{n} magnons: {int(np.sum(np.abs(e-(EF+n*eps)) < 1e-8))} states at n*eps1 (next level +{e[np.abs(e-(EF+n*eps)) >= 1e-8].min()-(EF+n*eps):.4f})")
    t = time.time(); H = sector(N, bonds, 4); target = EF+4*eps
    e = np.sort(sla.eigsh(H, k=24, which="SA", tol=1e-12, ncv=120, return_eigenvectors=False))
    out.append(f"4 magnons (dim {H.shape[0]}): {int(np.sum(np.abs(e-target) < 1e-7))} states at n*eps1; lowest above: +{e[np.abs(e-target) >= 1e-7].min()-target:.5f} ({time.time()-t:.0f} s)")
    print("; ".join(out), flush=True)
