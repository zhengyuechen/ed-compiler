"""Exact diagonalisation used ONLY to debug the relaxation code and to compare with its output.
Nothing in the certificate or in the verifier imports this file."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def sector_states(n, nup):
    x = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(len(x), np.int64)
    for i in range(n):
        pc += (x >> i) & 1
    return x[pc == nup]


def perm_image(states, p):
    y = np.zeros_like(states)
    for i, pi in enumerate(p):
        y |= ((states >> i) & 1) << int(pi)
    return y


def swap_matrix(states, i, j):
    n = len(states)
    bi = (states >> i) & 1
    bj = (states >> j) & 1
    y = states ^ ((bi ^ bj) << i) ^ ((bi ^ bj) << j)
    col = np.searchsorted(states, y)
    return sp.csr_matrix((np.ones(n), (np.arange(n), col)), shape=(n, n))


def heisenberg(states, bonds):
    n = len(states)
    H = sp.csr_matrix((n, n))
    for i, j in bonds:
        H = H + 0.5 * swap_matrix(states, i, j) - 0.25 * sp.identity(n, format='csr')
    return H


def total_spin2(states, pts):
    """T^2 of the listed points"""
    n = len(states)
    T = 0.75 * len(pts) * sp.identity(n, format='csr')
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            T = T + swap_matrix(states, pts[a], pts[b]) - 0.5 * sp.identity(n, format='csr')
    return T


def lowest(H, k=6, dense_below=3000):
    n = H.shape[0]
    if n <= dense_below:
        w, v = np.linalg.eigh(H.toarray())
        return w, v
    w, v = spla.eigsh(H, k=k, which='SA', tol=1e-12, ncv=max(4 * k, 40))
    o = np.argsort(w)
    return w[o], v[:, o]


class State:
    """uniform mixture of the eigenvectors in `V` (columns), on the basis `states`"""

    def __init__(self, states, V):
        self.states = states
        self.V = V
        self.w = 1.0 / V.shape[1]

    def perm(self, p):
        y = perm_image(self.states, p)
        idx = np.searchsorted(self.states, y)
        return self.w * float(np.einsum('xa,xa->', self.V[idx], self.V))

    def dimers(self, pairs, n):
        """< prod (2 P_ij - 1) > for disjoint pairs"""
        tot = 0.0
        j = len(pairs)
        for mask in range(1 << j):
            p = np.arange(n)
            for a in range(j):
                if mask >> a & 1:
                    i, k = pairs[a]
                    p[i], p[k] = k, i
            tot += 2.0 ** bin(mask).count('1') * (-1.0) ** (j - bin(mask).count('1')) * self.perm(p)
        return tot


def singlet_ground(N, bonds, lam=20.0, tol=1e-8):
    """lowest level with total spin 0; returns (E0, State)"""
    st = sector_states(N, N // 2)
    H = heisenberg(st, bonds)
    w, v = lowest(H + lam * total_spin2(st, list(range(N))), k=12)
    sel = np.nonzero(w < w[0] + tol)[0]
    return w[0], State(st, v[:, sel]), H


def triplet_ground_with_ancillas(N, bonds, lam=20.0, tol=1e-8):
    """lowest level with total spin 1 of the lattice, purified by two ancilla spins (points N, N+1)
    that form a triplet, the whole being a singlet.  Returns (E1, State on N+2 points)."""
    n = N + 2
    st = sector_states(n, n // 2)
    H = heisenberg(st, bonds)
    pen = lam * total_spin2(st, list(range(n))) + lam * (sp.identity(len(st)) - swap_matrix(st, N, N + 1))
    w, v = lowest(H + pen, k=12)
    sel = np.nonzero(w < w[0] + tol)[0]
    return w[0], State(st, v[:, sel]), H


def gap(N, bonds):
    e0 = singlet_ground(N, bonds)[0]
    st = sector_states(N, N // 2 + 1)
    H = heisenberg(st, bonds)
    lam = 20.0
    # lowest S = 1: in the Sz = 1 sector, push S >= 2 up
    T = total_spin2(st, list(range(N)))
    w, v = lowest(H + lam * (T - 2.0 * sp.identity(len(st))), k=8)
    return e0, w[0], w[0] - e0
