#!/usr/bin/env python3
"""First order in the transverse coupling: the XXZ kagome model inside the Ising ground states.

    ising_eff.py <out.json> [--full 6000] [--szmax m] [--T 0.01:3:400] <label>:<A1x,A1y,A2x,A2y> ...

H = sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)].  At alpha = 0 the ground states are the configurations without a
triangle of three equal spins (energy -N/6, about exp(0.5018 N) of them).  To first order in alpha the levels are
-N/6 + alpha eps, eps the eigenvalues of

    T = (1/2) P sum_bonds (S+_i S-_j + S-_i S+_j) P        (P projects on these configurations),

which moves an up-down pair on a bond when the result is again such a configuration.  T conserves S_z and commutes
with the translations of the torus; it is diagonalised in every (S_z, momentum) block (orbit basis).  Blocks up to
--full states are diagonalised completely, larger ones give their lowest levels (sparse Lanczos); --szmax keeps the
sectors S_z = 0 ... m only (large tori).
Written per torus: the number of configurations, the lowest eps of every block, the gaps of S_z = 0 above the lowest
level at every momentum, and for every translation t whose square is a period (t^2 = 1 on the torus) the lowest
S_z = 0 level of the momenta with phase +1 and with phase -1 under t.  When all blocks are complete: the specific heat
per site of T alone as a function of tau = T/alpha (the alpha -> 0 limit of C at fixed T/alpha)."""
import sys, os, json, math, argparse
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import eigsh
import edc.lattice.clusters as L
import corr_tools as ct


def triangles(cl):
    nb = {i: set() for i in range(cl.N)}
    bonds = [tuple(sorted(b)) for b in cl.bonds(1)]
    for i, j in bonds:
        nb[i].add(j); nb[j].add(i)
    tris = sorted({tuple(sorted((i, j, k))) for i, j in bonds for k in nb[i] & nb[j]})
    assert len(tris) == 2*cl.N//3, (len(tris), cl.N)
    cover = {}
    for t in tris:
        for a in range(3):
            for b in range(a+1, 3):
                cover[(t[a], t[b])] = cover.get((t[a], t[b]), 0)+1
    assert sorted(cover) == sorted(set(bonds)) and set(cover.values()) == {1}
    return sorted(set(bonds)), tris


def manifold(N, tris):
    """All configurations (bit s = spin up on site s) without a triangle of three equal spins, sorted."""
    done = {s: [t for t in tris if max(t) == s] for s in range(N)}
    c = np.zeros(1, np.uint64)
    for s in range(N):
        c = np.concatenate([c, c | np.uint64(1 << s)])
        for t in done[s]:
            m = np.uint64(sum(1 << x for x in t)); v = c & m
            c = c[(v != 0) & (v != m)]
    return np.sort(c)


def popcount(c):
    c = c.copy(); n = np.zeros(len(c), np.int64)
    while True:
        nz = c != 0
        if not nz.any():
            return n
        n += (c & np.uint64(1)).astype(np.int64); c >>= np.uint64(1)


def permute(c, p):
    """Configurations after the site permutation p (the spin of site s goes to site p[s])."""
    out = np.zeros_like(c)
    for s, t in enumerate(p):
        out |= ((c >> np.uint64(s)) & np.uint64(1)) << np.uint64(t)
    return out


def translations(cl):
    return [(list(p), ij) for p, ij, nm in ct.space_group(cl) if nm == 'E']


def momenta(A, trans):
    """Characters of the translation group: [(k, chi over the translations)], k in lattice coordinates."""
    M = np.array([[A[0], A[1]], [A[2], A[3]]], float)
    out, seen = [], set()
    det = int(round(abs(np.linalg.det(M))))
    for m1 in range(det):
        for m2 in range(det):
            k = 2*math.pi*np.linalg.solve(M, np.array([m1, m2], float))
            chi = np.array([np.exp(1j*(k[0]*i+k[1]*j)) for _, (i, j) in trans])
            key = tuple(np.round(chi, 6))
            if key not in seen:
                seen.add(key); out.append((k, chi))
    assert len(out) == len(trans)
    return out


class Sector:
    """One S_z sector of the manifold: orbits under the translations and the moves of T between configurations."""

    def __init__(self, conf, bonds, trans):
        self.conf, self.n = conf, len(conf)
        img = np.stack([permute(conf, p) for p, _ in trans])                 # img[g, c] = g c
        self.gmin = np.argmin(img, axis=0)                                   # g_min c = representative
        rep = img[self.gmin, np.arange(self.n)]
        self.rep_of = np.searchsorted(conf, rep)
        self.is_rep = self.rep_of == np.arange(self.n)
        self.stab = (img == conf[None, :])                                   # stab[g, c]: g c = c
        self.orbit = len(trans)//self.stab.sum(axis=0)
        rows, cols = [], []
        for i, j in bonds:
            bi, bj = np.uint64(1 << i), np.uint64(1 << j)
            sel = np.nonzero(((conf >> np.uint64(i)) ^ (conf >> np.uint64(j))) & np.uint64(1))[0]
            new = conf[sel] ^ (bi | bj)
            pos = np.searchsorted(conf, new); pos[pos == self.n] = 0
            ok = conf[pos] == new
            rows.append(pos[ok]); cols.append(sel[ok])
        self.rows, self.cols = np.concatenate(rows), np.concatenate(cols)

    def full(self):
        return sps.csr_matrix((np.full(len(self.rows), 0.5), (self.rows, self.cols)), shape=(self.n, self.n))

    def block(self, chi):
        """T in the momentum block with characters chi (orbit basis): sparse Hermitian matrix."""
        ok = self.is_rep & np.all(np.abs(np.where(self.stab, chi[:, None], 1.0)-1.0) < 1e-9, axis=0)
        idx = -np.ones(self.n, np.int64); idx[ok] = np.arange(ok.sum())
        fr = ok[self.cols]                                                   # moves that start from a basis representative
        r, c = self.rows[fr], self.cols[fr]
        tgt = idx[self.rep_of[r]]
        keep = tgt >= 0
        r, c, tgt = r[keep], c[keep], tgt[keep]
        val = 0.5*np.conj(chi[self.gmin[r]])*np.sqrt(self.orbit[c]/self.orbit[self.rep_of[r]])
        m = int(ok.sum())
        return sps.csr_matrix((val, (tgt, idx[c])), shape=(m, m))


def levels(B, full=6000, nlow=12):
    m = B.shape[0]
    if m == 0:
        return np.zeros(0), True
    if m <= full:
        A = B.toarray()
        assert np.abs(A-A.conj().T).max() < 1e-10
        return np.linalg.eigvalsh(A), True
    w = eigsh(B, k=min(nlow, m-2), which='SA', tol=1e-10, return_eigenvectors=False)
    return np.sort(w), False


def run(label, A, full=6000, T=None, log=print, szmax=None):
    cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N
    bonds, tris = triangles(cl)
    trans = translations(cl)
    moms = momenta(A, trans)
    conf = manifold(N, tris)
    nup = popcount(conf)
    order2 = [gi for gi, (p, ij) in enumerate(trans) if list(p) != list(range(N)) and all(p[p[s]] == s for s in range(N))]
    res = dict(label=label, cluster=list(A), N=N, configurations=int(len(conf)), entropy=math.log(len(conf))/N,
               order2=[list(trans[g][1]) for g in order2], blocks=[])
    complete = True
    allE = []
    for n_up in range(N//2, N+1):
        cs = conf[nup == n_up]
        if not len(cs):
            continue
        if szmax is not None and n_up-N//2 > szmax:
            complete = False
            continue
        sec = Sector(cs, bonds, trans)
        for k, chi in moms:
            B = sec.block(chi)
            w, comp = levels(B, full)
            complete &= comp
            res['blocks'].append(dict(Sz=n_up-N//2, k_over_pi=[float(x/math.pi) % 2 for x in k], dim=int(B.shape[0]), complete=bool(comp),
                                      signs=[int(round(chi[g].real)) for g in order2], low=[float(x) for x in w[:12]]))
            if comp:
                allE.append((2.0 if n_up != N//2 else 1.0, w))
    e0 = min(b['low'][0] for b in res['blocks'] if b['low'])
    g = [b for b in res['blocks'] if b['low'] and abs(b['low'][0]-e0) < 1e-9]
    res['eps0'] = e0; res['ground'] = [(b['Sz'], b['k_over_pi']) for b in g]
    z0 = [b for b in res['blocks'] if b['Sz'] == 0 and b['low']]
    res['Sz0_gaps'] = sorted(([b['low'][0]-e0, b['k_over_pi'], b['signs']] for b in z0), key=lambda x: x[0])
    res['families'] = []
    for a, g_ in enumerate(order2):
        plus = min(b['low'][0] for b in z0 if b['signs'][a] == 1)-e0
        minus = min(b['low'][0] for b in z0 if b['signs'][a] == -1)-e0
        res['families'].append(dict(translation=list(trans[g_][1]), plus=plus, minus=minus))
    log(f"{label}: N = {N}, {len(conf)} configurations (ln/N = {res['entropy']:.4f}), eps0 = {e0:.6f} in (S_z, k/pi) = "
        + ', '.join(f"({s}; {k[0]:.3f}, {k[1]:.3f})" for s, k in res['ground']))
    log('   S_z = 0 gaps by momentum: ' + ', '.join(f"{x:.4f} [{k[0]:.2f},{k[1]:.2f}]" for x, k, _ in res['Sz0_gaps']))
    for f in res['families']:
        log(f"   translation {f['translation']}: lowest S_z = 0 level with phase +1 at {f['plus']:.4f}, with phase -1 at {f['minus']:.4f}")
    res['complete'] = bool(complete)
    if complete and T is not None:
        E = np.concatenate([w for _, w in allE]); W = np.concatenate([np.full(len(w), f) for f, w in allE])
        assert abs(W.sum()-len(conf)) < 1e-6, (W.sum(), len(conf))
        C, S = [], []
        for t in T:
            b = W*np.exp(-(E-e0)/t); z = b.sum(); u = (b*E).sum()/z
            C.append(float((b*(E-u)**2).sum()/z/t/t/N)); S.append(float((math.log(z)+(u-e0)/t)/N))
        res['tau'] = [float(t) for t in T]; res['C'] = C; res['S'] = S
        i = int(np.argmax(C))
        log(f"   first-order specific heat: largest C/N = {C[i]:.4f} at T/alpha = {T[i]:.4f}")
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('items', nargs='+'); ap.add_argument('--full', type=int, default=6000)
    ap.add_argument('--T', default='0.01:3:400'); ap.add_argument('--szmax', type=int, default=None)
    a = ap.parse_args()
    lo, hi, n = a.T.split(':'); T = np.geomspace(float(lo), float(hi), int(n))
    out = []
    for it in a.items:
        label, vec = it.split(':')
        out.append(run(label, [int(x) for x in vec.split(',')], a.full, T, log=lambda s: print(s, flush=True), szmax=a.szmax))
        json.dump(out, open(a.out, 'w'))
    print('wrote', a.out)
