#!/usr/bin/env python3
"""Kagome gap stage 4.4: how close the 128-spin Ritz levels are to the 104-spin B-type lowest level in
the central region.  Run in results/2026-11-24_stage4/physics/sz_cut:

    sz_cut_compare.py bl_K1.json ritz128_K1_9_copy.json [out.md]

Reference: level 0 of the 104-spin four-state space {B, B', A, A'}.  The two cylinders are aligned at their centres:
bonds 6 ... 11 of 104 spins against 8 ... 13 of 128 spins enclose the same 8 + 4 + 8 + 4 + 8 = 32 central spins.  Per
128-spin level: total-variation distance d_TV = (1/2) sum_m |P_128(S_z^L = m) - P_104(S_z^L = m)| at the central bond
(8 against 10), its mean over the six (and eight) central bonds, and the net S_z of the central 32 spins.  For pairs of
levels: the range of the left-half magnetisation (layers left of the central ring + half of it) over all normalised
combinations = the eigenvalues of that operator in the pair."""
import sys, json
import numpy as np


class Space:
    def __init__(self, wfile, hfile):
        T = json.load(open(wfile)); rz = json.load(open(hfile)); k = len(T['names']); assert rz['names'][:k] == T['names']
        self.W = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in T['W']]; self.S = np.array(rz['S'])[:k, :k]; self.H = np.array(rz['H'])[:k, :k]
        self.left = np.concatenate([[0], np.cumsum(T['layer_sizes'])]); self.n = len(T['layer_sizes'])
        w, U = np.linalg.eigh(self.S); keep = w > 1e-6; X = U[:, keep]/np.sqrt(w[keep]); self.lev, C = np.linalg.eigh(X.T @ self.H @ X); self.V = X @ C

    def dist(self, v, r):
        q = {m - self.left[r]/2.0: float(v @ M @ v) for m, M in self.W[r].items()}; tot = sum(q.values())
        return {s: x/tot for s, x in q.items()}

    def mean(self, v, r):
        return sum(s*x for s, x in self.dist(v, r).items())

    def szl(self, r):
        """Matrix of S_z^L(r) over the stored states."""
        return sum((m - self.left[r]/2.0)*M for m, M in self.W[r].items())

    def half_range(self, vs):
        c = (self.n - 1)//2; O = (self.szl(c) + self.szl(c+1))/2; B = np.array(vs).T; G = B.T @ self.S @ B; return np.linalg.eigvalsh(np.linalg.solve(G, B.T @ O @ B))


def tv(p, q):
    return 0.5*sum(abs(p.get(s, 0.0) - q.get(s, 0.0)) for s in set(p) | set(q))


if __name__ == '__main__':
    A = Space('szritz_104_K1.json', sys.argv[1]); B = Space('szritz_128_K1_9.json', sys.argv[2]); ref = A.V[:, 0]; ES = json.load(open('szritz_128_S.json'))['ritz'][0]['level']
    c4, c8 = (A.n - 1)//2, (B.n - 1)//2                                # central layers 8 and 10; central bonds 8 and 10
    L = [f'104 reference: level 0 of {{B, B\', A, A\'}}, E = {A.lev[0]:.7f}; central 32 spins {A.mean(ref, c4+3) - A.mean(ref, c4-2):.6f}', '',
         '| 128-spin level | gap | d_TV, central bond | mean d_TV, six central bonds | eight central bonds | S_z of the central 32 spins |', '|---|---|---|---|---|---|']
    for j in range(len(B.lev)):
        v = B.V[:, j]; d = [tv(B.dist(v, c8 + t), A.dist(ref, c4 + t)) for t in range(-3, 5)]
        L.append(f'| {j} | {B.lev[j]-ES:.8f} | {d[3]:.6f} | {np.mean(d[1:7]):.6f} | {np.mean(d):.6f} | {B.mean(v, c8+3) - B.mean(v, c8-2):.6f} |')
    L += ['', '| pair of levels | left-half S_z over all combinations |', '|---|---|']
    for name, sp, js in (('104, levels 0, 1', A, (0, 1)), ('128, levels 0, 1', B, (0, 1)), ('128, levels 7, 8', B, (7, 8))):
        r = sp.half_range([sp.V[:, j] for j in js]); L.append(f'| {name} | {r[0]:.6f} - {r[1]:.6f} |')
    print('\n'.join(L))
    if len(sys.argv) > 3:
        open(sys.argv[3], 'w').write('\n'.join(L) + '\n')
