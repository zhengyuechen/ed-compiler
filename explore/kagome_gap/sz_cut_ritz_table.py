#!/usr/bin/env python3
"""Table of the cut distributions of S_z in Ritz states (outputs of sz_cut_ritz.py), at the two central bonds.

    sz_cut_ritz_table.py DIR bl_K1.json bl_K0.json ritz128_K1_7.json out.md
DIR holds szritz_104_K1.json, szritz_104_K0.json, szritz_104_S.json, szritz_128_K1.json, szritz_128_S.json; the three
other files give S and H of the subspaces (levels of any subset of the states are formed here from W, S and H).
Per Ritz level: energy, mean and variance of the S_z left of the bond, the variance minus that of the lowest singlet Ritz
state at the same bond, that excess over mean (1 - mean), the probabilities of S_z^L = -1, 0, 1, 2; and what one
S_z = 1 object left of the bond with probability `mean` on the independent singlet background would give."""
import json, sys, os
import numpy as np
d, f104, f104k0, f128, out = sys.argv[1:6]
load = lambda f: json.load(open(os.path.join(d, f)))


def dists(W, sizes, v):
    left = np.concatenate([[0], np.cumsum(sizes)]); res = []
    for r, Wr in enumerate(W):
        q = {int(m) - left[r]/2.0: float(v @ np.array(M) @ v) for m, M in Wr.items()}; tot = sum(q.values()); mean = sum(s*x for s, x in q.items())/tot
        res.append(dict(mean=mean, var=sum((s - mean)**2*x for s, x in q.items())/tot, dist={s: x/tot for s, x in q.items()}))
    return res


def levels(S, H, keep):
    S = np.array(S)[np.ix_(keep, keep)]; H = np.array(H)[np.ix_(keep, keep)]; w, U = np.linalg.eigh(S); k = w > 1e-6; X = U[:, k]/np.sqrt(w[k]); lev, C = np.linalg.eigh(X.T @ H @ X)
    return lev, X @ C


L = ['| spins | states in the subspace | level | E | bond | mean | variance | minus singlet | / mean(1-mean) | P(-1) | P(0) | P(1) | P(2) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
jobs = ((104, 'szritz_104_K1.json', 'szritz_104_S.json', f104, {"B, B'": [0, 1], "A, A'": [2, 3], "B, B', A, A' (reported)": [0, 1, 2, 3]}, (8, 9)),
        (104, 'szritz_104_K0.json', 'szritz_104_S.json', f104k0, {"K=0: A0, A0', B0 (reported)": [0, 1, 2]}, (8, 9)),
        (128, 'szritz_128_K1.json', 'szritz_128_S.json', f128, {"A, A'": [0, 1], "A, A', C": [0, 1, 2], "A, A', C, random, random' (reported)": [0, 1, 2, 3, 4], "N, N'": [5, 6], 'all seven': list(range(7))}, (10, 11)))
for N, tf, sf, hf, sets, bonds in jobs:
    T = load(tf); Sg = load(sf); rz = json.load(open(hf)); k = len(T['names']); G = Sg['ritz'][0]['cuts']
    for b in bonds[:1]:
        g = {float(s): x for s, x in G[b]['dist'].items()}
        L.append(f'| {N} | singlet pair, lowest level | 0 | {Sg["ritz"][0]["level"]:.7f} | {b} | {G[b]["mean"]:+.3f} | {G[b]["var"]:.4f} | | | {g.get(-1.0, 0):.4f} | {g.get(0.0, 0):.4f} | {g.get(1.0, 0):.4f} | {g.get(2.0, 0):.4f} |')
    for name, keep in sets.items():
        lev, vec = levels(rz['S'], rz['H'], keep)
        for j in range(min(2, len(lev))):
            v = np.zeros(k); v[keep] = vec[:, j]; q = dists(T['W'], T['layer_sizes'], v)
            for b in bonds:
                x = q[b]; ex = x['var'] - G[b]['var']; p = x['dist']
                L.append(f'| {N} | {name} | {j} | {lev[j]:.7f} | {b} | {x["mean"]:.4f} | {x["var"]:.4f} | {ex:+.4f} | {ex/(x["mean"]*(1-x["mean"])):+.2f} | {p.get(-1.0, 0):.4f} | {p.get(0.0, 0):.4f} | {p.get(1.0, 0):.4f} | {p.get(2.0, 0):.4f} |')
            if 'reported' in name and j == 0:
                b = bonds[0]; mu = q[b]['mean']; g = {float(s): y for s, y in G[b]['dist'].items()}; pr = lambda m: mu*g.get(m - 1.0, 0) + (1 - mu)*g.get(float(m), 0)
                L.append(f'| {N} | one S_z = 1 object on the singlet background, same mean | | | {b} | {mu:.4f} | {G[b]["var"] + mu*(1-mu):.4f} | {mu*(1-mu):+.4f} | +1.00 | {pr(-1):.4f} | {pr(0):.4f} | {pr(1):.4f} | {pr(2):.4f} |')
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
