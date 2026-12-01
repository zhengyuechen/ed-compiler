#!/usr/bin/env python3
"""Kagome gap stage 4.4: single stored 128-spin states against the known ones.  Run in physics/sz_cut:

    sz_cut_project.py szritz_128_K1_11.json index [index ...]

Per state (index in the file): its weight inside the spans of groups of the other states (b^T S_g^-1 b), and its central
region against the 104-spin B-type lowest Ritz level (d_TV at the central bond and over the six central bonds, central
32 spins, left-half S_z).  The groups are set for the order A, A', C, random, random', N, N', o, o', ...
"""
import json, sys, numpy as np
T = json.load(open(sys.argv[1])); A = json.load(open('szritz_104_K1.json')); rz = json.load(open('../../104_BL/bl_K1.json')); Sg = json.load(open('szritz_128_S.json'))['ritz'][0]['cuts']
S = np.array(T['S']); names = T['names']; k = len(names); W = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in T['W']]; left = np.concatenate([[0], np.cumsum(T['layer_sizes'])])
# 104 reference
SA = np.array(rz['S']); HA = np.array(rz['H']); w, U = np.linalg.eigh(SA); X = U/np.sqrt(w); lev, C = np.linalg.eigh(X.T @ HA @ X); ref = (X @ C)[:, 0]; WA = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in A['W']]; leftA = np.concatenate([[0], np.cumsum(A['layer_sizes'])])
def dist(Wl, lf, v, r):
    q = {m - lf[r]/2.0: float(v @ M @ v) for m, M in Wl[r].items()}; t = sum(q.values()); return {s: x/t for s, x in q.items()}
def mean(d): return sum(s*x for s, x in d.items())
def tv(p, q): return 0.5*sum(abs(p.get(s, 0) - q.get(s, 0)) for s in set(p) | set(q))
print(np.array2string(S[9:, :], precision=4, suppress_small=True, max_line_width=220))
groups = {'seven old states': list(range(7)), "o, o'": [7, 8], 'nine': list(range(9)), "N, N'": [5, 6], "A, A', random, random'": [0, 1, 3, 4], 'C': [2]}
for a in sys.argv[2:]:
    a = int(a); print('==', names[a]); e = np.zeros(k); e[a] = 1
    for g, idx in groups.items():
        b = S[idx, a]; print(f'   weight in span{{{g}}}: {b @ np.linalg.solve(S[np.ix_(idx, idx)], b):.6f}')
    d = [tv(dist(W, left, e, 10+t), dist(WA, leftA, ref, 8+t)) for t in range(-2, 4)]; dm = dist(W, left, e, 10); v = sum((s - mean(dm))**2*x for s, x in dm.items())
    print(f'   central bond: mu {mean(dm):.4f} dV {v - Sg[10]["var"]:+.4f} d_TV {d[2]:.6f}; six central bonds mean d_TV {np.mean(d):.6f}; central 32 spins {mean(dist(W, left, e, 13)) - mean(dist(W, left, e, 8)):.6f}; left half {(mean(dist(W, left, e, 10)) + mean(dist(W, left, e, 11)))/2:.4f}')

# ---- the author 11-24: what is left outside the old nine-state space, and the mirror-averaged distance
def outside(idx_old, a):
    """Coefficients (over all states) of state a minus its projection on span(idx_old), and the weight left."""
    b = S[idx_old, a]; c = np.zeros(k); c[a] = 1.0; c[idx_old] -= np.linalg.solve(S[np.ix_(idx_old, idx_old)], b); return c, float(c @ S @ c)
def mirror_dist(d, tot_sz=1.0):
    return {tot_sz - s: x for s, x in d.items()}                       # S_z left of bond r in the mirror image = total - S_z left of bond n - r
n_l = len(T['layer_sizes'])
if len(sys.argv) > 3:
    old = list(range(9)); ends = [int(x) for x in sys.argv[2:4]]; res = [outside(old, a) for a in ends]
    print('weight outside the old nine-state space:', [f'{100*w:.6f} %' for c, w in res])
    ov = (res[0][0] @ S @ res[1][0])/np.sqrt(res[0][1]*res[1][1]); print(f'overlap of the two normalised remainders: {abs(ov):.6f} (squared {100*ov*ov:.6f} %)')
    B = S[np.ix_([7, 8], ends)]; P = B.T @ np.linalg.solve(S[np.ix_([7, 8], [7, 8])], B); G = S[np.ix_(ends, ends)]; print(f"largest weight in span{{o, o'}} over all combinations of the two: {100*np.linalg.eigvals(np.linalg.solve(G, P)).real.max():.6f} %")
    for a in [int(x) for x in sys.argv[2:]]:
        e = np.zeros(k); e[a] = 1; d0 = []; dm = []
        for t in range(-2, 4):
            p = dist(W, left, e, 10 + t); pm = mirror_dist(dist(W, left, e, n_l - (10 + t))); mix = {s: 0.5*(p.get(s, 0) + pm.get(s, 0)) for s in set(p) | set(pm)}; q = dist(WA, leftA, ref, 8 + t)
            d0.append(tv(p, q)); dm.append(tv(mix, q))
        print(f'{names[a]}: six-bond mean d_TV {np.mean(d0):.6f}; equal-weight mixture with the mirror image {np.mean(dm):.6f}')
