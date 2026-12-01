#!/usr/bin/env python3
"""Would gates that keep S_z ("disentanglers") shrink the bond of a cylinder MPS?  A count on exact states.

Take the exact ground state of a cylinder and the cut between the two middle rings.  Before the cut is made, apply one
layer of two-spin gates, each on a pair of spins facing each other across the cut (one gate per position around the
ring, all equal, so that momentum survives too).  The most general such gate that keeps S_z, up to rotations of single
spins (which cannot change the cut), has three angles:
    |uu> -> e^{i chi} |uu>,   |dd> -> |dd>,   (|ud>, |du>) -> rotation by theta with phase phi on the off-diagonal.
For every gate: entropy of the cut and the number of states needed for a given discarded weight.  If the best gate
does not lower the number of states by a large factor, a layer of such gates in front of DMRG cannot pay for the more
complicated Hamiltonian it leaves behind.
Usage: disentangle_count.py Lx Ly [J2] [square|triangular] [layers]"""
import sys, itertools, math
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import minimize
from mps_ref import cylinder_bonds


def ground_state(Lx, Ly, J2=0.0, kind='square'):
    N = Lx*Ly; nup = N//2
    states = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); states.sort()
    n = len(states); diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, J in cylinder_bonds(Lx, Ly, J2=J2, kind=kind):
        bi, bj = (states >> i) & 1, (states >> j) & 1
        diag += J*np.where(bi == bj, 0.25, -0.25)
        sel = np.nonzero(bi != bj)[0]; tgt = np.searchsorted(states, states[sel] ^ ((1 << i) | (1 << j)))
        rows.append(tgt); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    E, V = sla.eigsh(H, k=1, which='SA', tol=1e-12)
    return float(E[0]), states, V[:, 0]


class Cut:
    def __init__(self, states, N, nleft):
        self.states = states; low = states & ((1 << nleft)-1); high = states >> nleft
        ml = np.array([bin(int(x)).count('1') for x in np.unique(low)]); ul = np.unique(low); uh = np.unique(high)
        self.blocks = []
        pc = np.array([bin(int(x)).count('1') for x in low])
        for m in np.unique(pc):
            sel = np.nonzero(pc == m)[0]; l = np.unique(low[sel]); h = np.unique(high[sel])
            self.blocks.append((sel, np.searchsorted(l, low[sel]), np.searchsorted(h, high[sel]), len(l), len(h)))

    def spectrum(self, psi):
        lam = []
        for sel, a, b, nl, nh in self.blocks:
            M = np.zeros((nl, nh), dtype=psi.dtype); M[a, b] = psi[sel]
            lam.append(np.linalg.svd(M, compute_uv=False)**2)
        lam = np.sort(np.concatenate(lam))[::-1]
        return lam/lam.sum()


def measures(lam, eps=(1e-4, 1e-6, 1e-8)):
    p = lam[lam > 1e-300]; S = float(-(p*np.log(p)).sum()); tail = lam[::-1].cumsum()[::-1]            # tail[i] = weight from i on
    return S, [int(np.sum(tail > e)) for e in eps]


class Gates:
    def __init__(self, states, pairs):
        self.plan = []
        for i, j in pairs:
            bi, bj = (states >> i) & 1, (states >> j) & 1
            s01 = np.nonzero((bi == 0) & (bj == 1))[0]; p10 = np.searchsorted(states, states[s01] ^ ((1 << i) | (1 << j)))
            self.plan.append((s01, p10, np.nonzero((bi == 1) & (bj == 1))[0]))

    def apply(self, psi, theta, phi=0.0, chi=0.0):
        c, s = math.cos(theta), math.sin(theta); out = psi.astype(complex if (phi or chi) else psi.dtype).copy()
        e = complex(math.cos(phi), math.sin(phi)) if phi else 1.0
        for s01, p10, s11 in self.plan:
            a, b = out[s01].copy(), out[p10].copy()
            out[s01] = c*a - s*np.conj(e)*b; out[p10] = s*e*a + c*b
            if chi:
                out[s11] = out[s11]*complex(math.cos(chi), math.sin(chi))
        return out


if __name__ == '__main__':
    Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    kind = sys.argv[4] if len(sys.argv) > 4 else 'square'; N = Lx*Ly; xc = Lx//2
    E, states, psi = ground_state(Lx, Ly, J2, kind); cut = Cut(states, N, xc*Ly)
    S0, D0 = measures(cut.spectrum(psi))
    print(f'{kind} cylinder of {Lx} rings x {Ly}' + (f', J2 = {J2}' if J2 else '') + f': E = {E:.8f}; cut between rings {xc-1} and {xc}')
    print(f'  no gates: entropy {S0:.4f}, states for discarded weight 1e-4 / 1e-6 / 1e-8: {D0}')
    site = lambda x, y: x*Ly + (y % Ly)
    families = {'facing pairs (y, y)': [(site(xc-1, y), site(xc, y)) for y in range(Ly)]}
    if True:
        families['diagonal pairs (y, y+1)'] = [(site(xc-1, y), site(xc, y+1)) for y in range(Ly)]
    for name, pairs in families.items():
        g = Gates(states, pairs); best = None
        for chi in (0.0, math.pi):                                      # real gates first: a scan of theta
            for th in np.linspace(0, math.pi, 37)[:-1]:
                S, D = measures(cut.spectrum(g.apply(psi, th, 0.0, chi)))
                if best is None or S < best[0]:
                    best = (S, D, th, 0.0, chi)
        print(f'  {name}, real gates, best of the scan: theta = {best[2]/math.pi:.3f} pi, sign on |uu> {"-" if best[4] else "+"}: '
              f'entropy {best[0]:.4f}, states {best[1]}')
        f = lambda x: measures(cut.spectrum(g.apply(psi, x[0], x[1], x[2])))[0]
        res = min((minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=300))
                   for x0 in ([best[2], 0.0, best[4]], [0.3, 0.5, 0.5], [1.0, 1.0, 2.0], [2.0, -0.7, 1.0])), key=lambda r: r.fun)
        S, D = measures(cut.spectrum(g.apply(psi, *res.x)))
        print(f'  {name}, general gates (three angles, entropy minimised): theta = {res.x[0]/math.pi:.3f} pi, phi = {res.x[1]/math.pi:.3f} pi, '
              f'chi = {res.x[2]/math.pi:.3f} pi: entropy {S:.4f}, states {D}')
        # second objective: the number of states itself (through the Renyi entropy of order 1/2, which weights the tail)
        f2 = lambda x: 2*math.log(np.sqrt(cut.spectrum(g.apply(psi, x[0], x[1], x[2]))).sum())
        res = min((minimize(f2, x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=300))
                   for x0 in ([best[2], 0.0, best[4]], [0.3, 0.5, 0.5], [1.0, 1.0, 2.0])), key=lambda r: r.fun)
        S, D = measures(cut.spectrum(g.apply(psi, *res.x)))
        print(f'  {name}, general gates (Renyi-1/2 minimised): theta = {res.x[0]/math.pi:.3f} pi, phi = {res.x[1]/math.pi:.3f} pi, '
              f'chi = {res.x[2]/math.pi:.3f} pi: entropy {S:.4f}, states {D}')
