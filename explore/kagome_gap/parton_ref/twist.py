"""Twist scan on one cluster: S^z-twisted boundary conditions (theta1, theta2) along T1, T2.
ED: gap_z(theta) = E_min(S^z=1) - E_min(S^z=0).   Mean field: spinons of spin sigma see sigma*theta/2 on top
of the Z2 sector; Delta_MF(theta) = HOMO-LUMO gap in the sector of lowest mean-field energy.
Dirac picture predicts gap_z(theta) ~ Z * Delta_MF(theta), with a deep dip where Delta_MF -> 0."""
import sys, json, time, itertools
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
import mf, ed

class TwTorus(mf.KTorus):
    def signed_wraps(self):
        out = {}
        for st in self.index:
            i, _ = self.site(st)
            for nb in mf.nbrs(st):
                j, k = self.site(nb)
                if i < j: out[(i, j)] = (int(k[0]), int(k[1]))
                else: out.setdefault((j, i), (-int(k[0]), -int(k[1])))
        return out

def mf_gap(tor, sw, theta):
    x, rank, bidx = mf.ansatz(tor); best = None; res = []
    for m1, m2 in itertools.product((0, 1), repeat=2):
        h = np.zeros((tor.N, tor.N), dtype=complex)
        for b, k in bidx.items():
            w = sw[b]; ph = np.exp(0.5j * (theta[0] * w[0] + theta[1] * w[1]))
            s = (-1) ** (int(x[k]) + m1 * (w[0] % 2) + m2 * (w[1] % 2))
            h[b[0], b[1]] += -s * ph; h[b[1], b[0]] += -s * np.conj(ph)
        e = np.linalg.eigvalsh(h); n = tor.N // 2
        res.append((2 * e[:n].sum(), e[n] - e[n - 1]))
    Emin = min(r[0] for r in res)
    return dict(gap_gs=float(min(r[1] for r in res if r[0] < Emin + 1e-9)), gaps=[float(r[1]) for r in res],
                E=[float(r[0]) for r in res])

class TwSec:
    def __init__(self, N, ndown, bonds, sw, theta):
        self.st = ed.sector_states(N, ndown); self.dim = len(self.st); self.terms = []
        self.diag = np.zeros(self.dim)
        for (i, j) in bonds:
            x = self.st; bi = (x >> i) & 1; bj = (x >> j) & 1; diff = bi != bj
            self.diag += np.where(diff, -0.25, 0.25)
            phi = theta[0] * sw[(i, j)][0] + theta[1] * sw[(i, j)][1]
            rows = np.nonzero(diff)[0]
            partner = np.searchsorted(self.st, x[rows] ^ ((1 << i) | (1 << j))).astype(np.int32)
            phase = np.where(bi[rows] == 0, np.exp(1j * phi), np.exp(-1j * phi)) * 0.5   # y has i up, j down -> e^{+i phi}
            self.terms.append((rows.astype(np.int32), partner, phase))
    def matvec(self, v):
        v = np.asarray(v).ravel(); out = self.diag * v
        for rows, partner, phase in self.terms: out[rows] += phase * v[partner]
        return out
    def lowest(self):
        op = LinearOperator((self.dim, self.dim), matvec=self.matvec, dtype=np.complex128)
        return float(np.sort(eigsh(op, k=1, which='SA', tol=1e-10, maxiter=5000, ncv=24, return_eigenvectors=False))[0])

def scan(name, T1, T2, thetas):
    tor = TwTorus(T1, T2); sw = tor.signed_wraps(); N = tor.N; out = []
    for th in thetas:
        t0 = time.time()
        e0 = TwSec(N, N // 2, tor.bonds, sw, th).lowest(); e1 = TwSec(N, N // 2 - 1, tor.bonds, sw, th).lowest()
        m = mf_gap(tor, sw, th)
        rec = dict(theta=[float(th[0]), float(th[1])], E0=e0, E1=e1, gap_z=e1 - e0, mf_gap=m['gap_gs'], mf_gaps=m['gaps'])
        out.append(rec)
        print(name, 'theta/pi=(%.3f,%.3f) gap_z=%.6f mf_gap=%.4f  [%.0fs]' % (th[0] / np.pi, th[1] / np.pi, e1 - e0, m['gap_gs'], time.time() - t0), flush=True)
    json.dump(out, open('twist_%s.json' % name, 'w'), indent=1); return out

if __name__ == '__main__':
    name = sys.argv[1]
    cl = {'18b': ((2, 0), (0, 3)), '18a': ((2, -1), (0, 3)), '12': ((2, 0), (0, 2)), '24c': ((2, 0), (0, 4)), '24': ((1, 2), (-3, 2))}[name]
    n1, n2 = int(sys.argv[2]), int(sys.argv[3])
    thetas = [(2 * np.pi * a / n1, np.pi * b / n2) for a in range(n1) for b in range(n2 + 1)]
    scan(name, cl[0], cl[1], thetas)
