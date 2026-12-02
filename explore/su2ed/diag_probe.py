#!/usr/bin/env python3
"""Diagnosis of the site-spin probe (kagome 12): for every sublattice a and momentum q, the level/weight list of su2ed
against the full space, for the pattern exp(-i q.r) and exp(+i q.r), and su2ed with q or -q."""
import numpy as np
import su2ed_proto as S, su2ed_probe as PR

A1, A2 = (2, 0), (0, 2)
E0 = S.KagomeSU2(A1, A2)
cl, P = E0.cl, E0.part
N, Nc = cl.N, cl.Nc
pos = np.array([np.array(cl.cell_of[i % Nc], float) + np.array([float(v) for v in cl.basis[i // Nc]]) for i in range(N)])
print('cells', [cl.cell_of[c] for c in range(Nc)], 'basis', cl.basis, 'ks', [tuple(np.round(k, 3)) for k in P.ks], flush=True)
print('phi', np.round(E0.phi, 3).tolist(), flush=True)
states = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2])
idx = {int(s): i for i, s in enumerate(states)}
Hf = np.zeros((len(states), len(states)))
for (i, j) in cl.bonds(1):
    for r, s in enumerate(states):
        si, sj = (s >> i) & 1, (s >> j) & 1
        Hf[r, r] += 0.25 if si == sj else -0.25
        if si != sj:
            Hf[idx[int(s ^ (1 << i) ^ (1 << j))], r] += 0.5
evf, Vf = np.linalg.eigh(Hf)
g0 = Vf[:, 0]
szf = np.array([[((s >> i) & 1) - 0.5 for i in range(N)] for s in states])


def lev(ev, w):
    out = []
    for e, x in sorted(zip(ev, w)):
        if out and abs(e - out[-1][0]) < 1e-8:
            out[-1][1] += x
        else:
            out.append([e, x])
    return [(round(e, 9), round(x, 10)) for e, x in out if x > 1e-12]


def full(a, k, sgn):
    c = np.array([(1.0 if i // Nc == a else 0.0) * np.exp(sgn * 1j * (k[0] * pos[i, 0] + k[1] * pos[i, 1])) for i in range(N)]) / np.sqrt(Nc)
    v = (szf @ c) * g0
    return lev(evf - evf[0], np.abs(Vf.conj().T @ v) ** 2)


Ein = S.KagomeSU2(A1, A2, Stot=0, part=P)
evi, Vi = np.linalg.eigh(Ein.dense()); gs = Vi[:, 0]
for q in range(P.nk):
    for qq, tag in ((q, 'q'), (P.neg[q], '-q')):
        Eout = S.KagomeSU2(A1, A2, K=P.add[Ein.K, qq], Stot=1, part=P)
        evo, Vo = np.linalg.eigh(Eout.dense())
        for a in range(3):
            ca = np.zeros(3, complex); ca[a] = 1
            y = PR.site_probe(Ein, Eout, ca, qq, gs)
            Ls = lev(evo - evi[0], np.abs(Vo.T @ y) ** 2)
            res = []
            for sgn in (-1, 1):
                Lf = full(a, P.ks[q], sgn)
                ok = len(Lf) == len(Ls) and max(max(abs(u[0] - v[0]), abs(u[1] - v[1])) for u, v in zip(Lf, Ls)) < 1e-9
                res.append('ok' if ok else f'x({len(Lf)} vs {len(Ls)})')
            print(f'q={q} k={tuple(np.round(P.ks[q], 3))} su2ed {tag:2s} a={a}: full exp(-iqr) {res[0]}, exp(+iqr) {res[1]}', flush=True)
