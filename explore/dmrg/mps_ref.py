#!/usr/bin/env python3
"""Reference DMRG, written to be read and measured, not to be fast.  Dense tensors, no symmetries, two-site
updates, snake MPS, finite systems.  It is the yardstick for every later idea: energies against exact diagonalisation,
and counts of the three cost factors (bond dimension, products per site, sweeps).

Conventions.  MPS tensor A[i]: (left bond, physical, right bond).  MPO tensor W[i]: (left, right, out, in).
Left environment L: (bra bond, MPO bond, ket bond); the same for R.
H = sum over bonds J (Sz Sz + (S+ S- + S- S+)/2); the MPO keeps one state per (source site, operator) whose bond is
still open, plus "nothing yet" (0) and "done" (1)."""
import sys, time, math
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

SZ = np.diag([0.5, -0.5]); SP = np.array([[0., 1.], [0., 0.]]); SM = SP.T.copy(); ID = np.eye(2)


def heisenberg_mpo(N, bonds):
    """bonds: list of (i, j, J) with i < j in snake order."""
    out = {}
    for i, j, J in bonds:
        i, j = min(i, j), max(i, j); out.setdefault(i, []).append((j, J))
    def open_after(i):                                            # (source, op) pairs with a target beyond site i
        return [(s, c) for s in range(i+1) for c in range(3) if any(t > i for t, _ in out.get(s, []))]
    Ws = []; left = []
    for i in range(N):
        right = open_after(i) if i < N-1 else []
        wl, wr = (2+len(left) if i > 0 else 1), (2+len(right) if i < N-1 else 1)
        W = np.zeros((wl, wr, 2, 2))
        li = (lambda name: 0) if i == 0 else (lambda name: {'start': 0, 'done': 1}[name])
        ri = (lambda name: 0) if i == N-1 else (lambda name: {'start': 0, 'done': 1}[name])
        ops = (SZ, SP, SM); partner = (SZ, SM, SP); coef = (1.0, 0.5, 0.5)
        if i < N-1:
            W[li('start'), ri('start')] += ID                     # nothing started yet
        if i > 0:
            W[li('done'), ri('done')] += ID                       # everything finished
        for c in range(3):
            if (i, c) in right:
                W[li('start'), 2+right.index((i, c))] += ops[c]   # open a string at site i
        for a, (s, c) in enumerate(left):
            for t, J in out.get(s, []):
                if t == i:
                    W[2+a, ri('done')] += J*coef[c]*partner[c]    # close it here
            if (s, c) in right:
                W[2+a, 2+right.index((s, c))] += ID               # or pass through
        Ws.append(W); left = right
    return Ws


def dmrg(Ws, D, sweeps=8, tol=1e-9, seed=0, log=None, cutoff=1e-12):
    N = len(Ws); rng = np.random.default_rng(seed)
    dims = [1]+[min(2**min(i, N-i), 4) for i in range(1, N)]+[1]
    A = [rng.standard_normal((dims[i], 2, dims[i+1])) for i in range(N)]
    for i in range(N-1, 0, -1):                                   # right-orthonormalise
        M = A[i].reshape(A[i].shape[0], -1); Q, Rm = np.linalg.qr(M.T)
        A[i] = Q.T.reshape(-1, 2, A[i].shape[2]); A[i-1] = np.tensordot(A[i-1], Rm.T, axes=(2, 0))
    A[0] /= np.linalg.norm(A[0])
    L = [None]*(N+1); R = [None]*(N+1); L[0] = np.ones((1, 1, 1)); R[N] = np.ones((1, 1, 1))
    def grow_R(i):
        T = np.tensordot(A[i], R[i+1], axes=(2, 2))               # (l, s, bra_r, w_r)
        T = np.tensordot(T, Ws[i], axes=([1, 3], [3, 1]))         # (l, bra_r, w_l, out)
        R[i] = np.tensordot(A[i].conj(), T, axes=([1, 2], [3, 1])).transpose(0, 2, 1)   # (bra_l, w_l, ket_l)
    def grow_L(i):
        T = np.tensordot(L[i], A[i], axes=(2, 0))                 # (bra_l, w_l, s, r)
        T = np.tensordot(T, Ws[i], axes=([1, 2], [0, 3]))         # (bra_l, r, w_r, out)
        L[i+1] = np.tensordot(A[i].conj(), T, axes=([0, 1], [0, 3])).transpose(0, 2, 1) # (bra_r, w_r, ket_r)
    for i in range(N-1, 1, -1):
        grow_R(i)
    stats = dict(products=0, solves=0, t_products=0.0, t_svd=0.0, energies=[], maxD=0, truncation=0.0)
    E = None
    for sw in range(sweeps):
        trunc = 0.0
        order = list(range(N-1)) if sw % 2 == 0 else list(range(N-2, -1, -1))
        for i in order:
            Li, Rj, W1, W2 = L[i], R[i+2], Ws[i], Ws[i+1]
            shp = (A[i].shape[0], 2, 2, A[i+1].shape[2])
            def mv(v):
                t0 = time.perf_counter()
                th = v.reshape(shp)
                T = np.tensordot(Li, th, axes=(2, 0))             # (bra_l, w_l, s1, s2, r)
                T = np.tensordot(T, W1, axes=([1, 2], [0, 3]))    # (bra_l, s2, r, w_m, o1)
                T = np.tensordot(T, W2, axes=([3, 1], [0, 3]))    # (bra_l, r, o1, w_r, o2)
                T = np.tensordot(T, Rj, axes=([1, 3], [2, 1]))    # (bra_l, o1, o2, bra_r)
                stats['products'] += 1; stats['t_products'] += time.perf_counter()-t0
                return T.reshape(-1)
            th0 = np.tensordot(A[i], A[i+1], axes=(2, 0)).reshape(-1)
            n = th0.size
            if n <= 16:
                Hd = np.array([mv(e) for e in np.eye(n)]).T; w, v = np.linalg.eigh((Hd+Hd.T)/2); E, th = w[0], v[:, 0]
            else:
                w, v = eigsh(LinearOperator((n, n), matvec=mv, dtype=float), k=1, which='SA', v0=th0, tol=tol, ncv=min(n-1, 12))
                E, th = w[0], v[:, 0]
            stats['solves'] += 1
            t0 = time.perf_counter()
            U, S, Vh = np.linalg.svd(th.reshape(shp[0]*2, 2*shp[3]), full_matrices=False)
            keep = min(D, int(np.sum(S > cutoff*S[0]))); trunc += float(np.sum(S[keep:]**2))
            U, S, Vh = U[:, :keep], S[:keep], Vh[:keep]; S /= np.linalg.norm(S)
            stats['t_svd'] += time.perf_counter()-t0; stats['maxD'] = max(stats['maxD'], keep)
            if sw % 2 == 0:
                A[i] = U.reshape(shp[0], 2, keep); A[i+1] = (S[:, None]*Vh).reshape(keep, 2, shp[3]); grow_L(i)
            else:
                A[i] = (U*S).reshape(shp[0], 2, keep); A[i+1] = Vh.reshape(keep, 2, shp[3]); grow_R(i+1)
        stats['energies'].append(float(E)); stats['truncation'] = trunc
        if log:
            log(f'  sweep {sw+1}: E = {E:.10f}, discarded weight in the sweep {trunc:.2e}, products so far {stats["products"]}')
    return float(E), A, stats


def cylinder_bonds(Lx, Ly, J2=0.0, kind='square'):
    site = lambda x, y: x*Ly + (y % Ly); b = []
    for x in range(Lx):
        for y in range(Ly):
            if Ly > 2 or y == 0:
                b.append((site(x, y), site(x, y+1), 1.0))
            if x+1 < Lx:
                b.append((site(x, y), site(x+1, y), 1.0))
                if kind == 'triangular':
                    b.append((site(x, y), site(x+1, y+1), 1.0))
                elif J2:
                    b.append((site(x, y), site(x+1, y+1), J2)); b.append((site(x, y), site(x+1, y-1), J2))
    return [(min(i, j), max(i, j), J) for i, j, J in b]


if __name__ == '__main__':
    Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); Ds = [int(v) for v in sys.argv[3].split(',')]
    exact = float(sys.argv[4]) if len(sys.argv) > 4 else None; kind = sys.argv[5] if len(sys.argv) > 5 else 'square'
    Ws = heisenberg_mpo(Lx*Ly, cylinder_bonds(Lx, Ly, kind=kind))
    print(f'{kind} cylinder {Lx} x {Ly}: MPO bond dimensions {[W.shape[1] for W in Ws[:-1]]}')
    for D in Ds:
        t0 = time.perf_counter(); E, A, st = dmrg(Ws, D, sweeps=8 if D < 200 else 6)
        dt = time.perf_counter()-t0
        print(f'D = {D:4d}: E = {E:.8f}' + (f' (error {E-exact:.1e})' if exact is not None else '') +
              f' | {st["products"]} products in {st["solves"]} local solves ({st["products"]/st["solves"]:.1f} each) | '
              f'{dt:.1f} s: products {st["t_products"]:.1f} s, SVD {st["t_svd"]:.1f} s | discarded weight last sweep {st["truncation"]:.1e}', flush=True)
