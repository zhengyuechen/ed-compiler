#!/usr/bin/env python3
"""Reference ground-state energy of the Heisenberg model on an Lx x Ly torus in the full S_z = 0 space (scipy).
Usage: sz_reference.py Lx Ly [square|triangular]"""
import sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); tri = len(sys.argv) > 3 and sys.argv[3] == 'triangular'; N = Lx*Ly; t0 = time.time()
full = np.arange(1 << N, dtype=np.int64); pc = np.zeros(1 << N, np.int8)
for b in range(N):
    pc += ((full >> b) & 1).astype(np.int8)
sz0 = full[pc == N//2]; del full, pc
site = lambda x, r: Lx*(r % Ly)+(x % Lx)
bonds = sorted({(min(site(x, r), site(x2, r2)), max(site(x, r), site(x2, r2))) for r in range(Ly) for x in range(Lx)
                for (x2, r2) in [(x+1, r), (x, r+1)]+([(x+1, r+1)] if tri else []) if site(x, r) != site(x2, r2)})
diag = np.zeros(len(sz0)); rr, cc = [], []
for (i, j) in bonds:
    anti = (((sz0 >> i) ^ (sz0 >> j)) & 1).astype(bool)
    diag += np.where(anti, -0.25, 0.25)
    c = np.nonzero(anti)[0]; rr.append(np.searchsorted(sz0, sz0[c] ^ ((1 << i) | (1 << j)))); cc.append(c)
rr = np.concatenate(rr); cc = np.concatenate(cc)
H = sp.coo_matrix((np.full(len(rr), 0.5), (rr, cc)), shape=(len(sz0),)*2).tocsr()+sp.diags(diag)
ev = sla.eigsh(H, k=3, which='SA', tol=1e-12)[0]
print(json.dumps(dict(Lx=Lx, Ly=Ly, N=N, lattice='triangular' if tri else 'square', sz_dim=len(sz0), nnz_per_column=H.nnz/len(sz0),
                      lowest=sorted(float(e) for e in ev), seconds=time.time()-t0)))
