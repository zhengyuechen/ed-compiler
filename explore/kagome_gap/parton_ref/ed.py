"""Matrix-free exact diagonalisation of the kagome Heisenberg model on small tori (N<=24).
H = sum_b (swap_b/2 - 1/4).  Lowest levels in the S^z=0 and S^z=1 sectors; total spin checked through ||S^+ psi||^2."""
import sys, json, time
import numpy as np
from itertools import combinations
from scipy.sparse.linalg import LinearOperator, eigsh
from mf import KTorus

def sector_states(N, ndown):
    if N <= 20:
        st = np.array([sum(1 << i for i in c) for c in combinations(range(N), ndown)], dtype=np.int64)
    else:                                   # faster enumeration by popcount filtering
        allx = np.arange(1 << N, dtype=np.int64); pc = np.zeros(1 << N, dtype=np.int8)
        for i in range(N): pc += ((allx >> i) & 1).astype(np.int8)
        st = allx[pc == ndown]
    return np.sort(st)

class Sec:
    def __init__(self, N, ndown, bonds):
        self.N = N; self.st = sector_states(N, ndown); self.dim = len(self.st); self.nb = len(bonds)
        self.idx = []
        for i, j in bonds:
            x = self.st; diff = ((x >> i) & 1) != ((x >> j) & 1)
            y = np.where(diff, x ^ ((1 << i) | (1 << j)), x)
            self.idx.append(np.searchsorted(self.st, y).astype(np.int32))
    def matvec(self, v):
        v = np.asarray(v).ravel(); out = -0.25 * self.nb * v
        for ix in self.idx: out += 0.5 * v[ix]
        return out
    def lowest(self, k=2, tol=1e-11):
        op = LinearOperator((self.dim, self.dim), matvec=self.matvec, dtype=np.float64)
        w, v = eigsh(op, k=k, which='SA', tol=tol, maxiter=5000, ncv=max(24, 2 * k + 8))
        o = np.argsort(w); return w[o], v[:, o]
    def splus_norm2(self, psi, ndown):
        """||S^+_tot psi||^2 = S(S+1) - m(m+1)."""
        up = sector_states(self.N, ndown - 1); phi = np.zeros(len(up))
        for i in range(self.N):
            sel = ((self.st >> i) & 1) == 1
            np.add.at(phi, np.searchsorted(up, self.st[sel] ^ (1 << i)), psi[sel])
        return float(phi @ phi)

def run(name, T1, T2):
    t0 = time.time(); tor = KTorus(T1, T2); N = tor.N; assert tor.simple
    s0 = Sec(N, N // 2, tor.bonds); w0, v0 = s0.lowest(k=3)
    n0 = s0.splus_norm2(v0[:, 0], N // 2)                  # = S(S+1) for the lowest S^z=0 state
    s1 = Sec(N, N // 2 + 1, tor.bonds); w1, v1 = s1.lowest(k=2)   # S^z = -1 sector (equivalent to +1)
    # for S^z=-1 use S^- : by spin-flip symmetry test the mirrored quantity through the flipped state
    flipped = Sec(N, N // 2 - 1, tor.bonds)
    # map psi(x) -> psi(~x): same amplitudes on complemented configurations
    comp = ((1 << N) - 1) ^ s1.st; order = np.argsort(comp); psi_up = v1[order, 0]
    n1 = flipped.splus_norm2(psi_up, N // 2 - 1)           # = S(S+1) - 2 for the lowest S^z=1 state
    rec = dict(name=name, T1=list(T1), T2=list(T2), N=N, E0=float(w0[0]), E0_next=[float(x) for x in w0[1:]],
               S0_SS1=n0, E1=float(w1[0]), E1_next=float(w1[1]), S1_SS1_minus_2=n1, gap=float(w1[0] - w0[0]),
               e=float(w0[0] / N), seconds=round(time.time() - t0, 1))
    print(json.dumps(rec), flush=True); return rec

if __name__ == '__main__':
    todo = [('12', (2, 0), (0, 2)), ('12x', (1, 1), (0, 4)), ('18a', (2, -1), (0, 3)), ('18b', (2, -2), (-2, -1)),
            ('24c', (2, 0), (0, 4)), ('24x3', (1, 3), (0, 8)), ('24x1', (1, 1), (0, 8)), ('24', (1, 2), (-3, 2))]
    out = []
    for name, T1, T2 in todo:
        out.append(run(name, T1, T2)); json.dump(out, open('ed_results.json', 'w'), indent=1)
