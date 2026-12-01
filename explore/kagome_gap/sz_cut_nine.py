#!/usr/bin/env python3
"""Kagome gap stage 4.4: the state of the orthogonal search 4685752 (o) and its mirror image against the seven stored
128-spin K = 1 candidates.  Run in results/2026-11-24_stage4/physics/sz_cut:

    sz_cut_nine.py [ritz128_K1_9.json]

From szritz_128_K1_9.json (sz_cut_ritz.py, mode none): weight of o and o' inside the seven-state space (b^T S7^-1 b), the
central-cut distribution of o, o + o', o - o'.  With the nine-state file: for every Ritz level the weight of span{o, o'}
(t^T S_oo^-1 t, t = S[o rows] v), of the seven-state space, and mean, variance minus the singlet Ritz state, P(-1), P(2) at bond 10."""
import json, sys, numpy as np
T = json.load(open('szritz_128_K1_9.json')); Sg = json.load(open('szritz_128_S.json')); G = Sg['ritz'][0]['cuts']; S = np.array(T['S']); sizes = T['layer_sizes']; left = np.concatenate([[0], np.cumsum(sizes)])
def cut(v, r):
    q = {int(m) - left[r]/2.0: float(v @ np.array(M) @ v) for m, M in T['W'][r].items()}; tot = sum(q.values()); mu = sum(s*x for s, x in q.items())/tot
    return mu, sum((s - mu)**2*x for s, x in q.items())/tot, {s: x/tot for s, x in q.items()}
S7 = S[:7, :7]
for a in (7, 8):
    b = S[:7, a]; print('weight of state', a, 'in the seven-state space: %.8f %%' % (100*b @ np.linalg.solve(S7, b)))
B = S[:7, 7:9]; P = B.T @ np.linalg.solve(S7, B); S2 = S[7:9, 7:9]; w = np.linalg.eigvals(np.linalg.solve(S2, P)).real; print('largest weight inside over combinations: %.6f %% -> outside at least %.6f %%' % (100*w.max(), 100*(1 - w.max())))
for name, c in (('single', [1, 0]), ('plus', [1, 1]), ('minus', [1, -1])):
    v = np.zeros(9); v[7:9] = c; v = v/np.sqrt(v @ S @ v); mu, var, d = cut(v, 10); print(name, 'mu %.4f dV %.6f' % (mu, var - G[10]['var']), 'P(-1), P(2) = %.4f %.4f' % (d.get(-1.0, 0), d.get(2.0, 0)))
if len(sys.argv) > 1:
    rz = json.load(open(sys.argv[1])); assert [n for n in rz['names']] == T['names']; Sr = np.array(rz['S']); H = np.array(rz['H']); print('S difference', np.abs(Sr - S).max())
    w, U = np.linalg.eigh(Sr); k = w > 1e-6; X = U[:, k]/np.sqrt(w[k]); lev, C = np.linalg.eigh(X.T @ H @ X); V = X @ C; ES = Sg['ritz'][0]['level']
    # weight of the span of the new pair in each level: |P_new psi|^2 with P_new the projector on span{o, o'}
    print('level  E  gap  weight of {o,o\'}  weight of the seven  mu  dV  P(-1) P(2)  coefficients')
    for j in range(len(lev)):
        v = V[:, j]; t = Sr[7:9, :] @ v; wn = t @ np.linalg.solve(Sr[7:9, 7:9], t); t7 = Sr[:7, :] @ v; w7 = t7 @ np.linalg.solve(Sr[:7, :7], t7); mu, var, d = cut(v, 10)
        print(f'{j}  {lev[j]:.7f}  {lev[j]-ES:.6f}  {wn:.4f}  {w7:.4f}  {mu:.4f}  {var-G[10]["var"]:+.4f}  {d.get(-1.0,0):.4f} {d.get(2.0,0):.4f}  {np.round(v, 3).tolist()}')
