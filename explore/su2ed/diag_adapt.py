#!/usr/bin/env python3
"""Diagnosis of AdaptedBasis on a cluster: per node orbit and spin, stabiliser, character patterns, ranks, the
idempotency of each projector and the condition of the probe frame."""
import sys
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD
A1, A2 = (int(sys.argv[1]), int(sys.argv[2])), (int(sys.argv[3]), int(sys.argv[4]))
E0 = S.KagomeSU2(A1, A2); P = E0.part
PG = PGm.PointGroup(E0, log=print)
print('ops', PG.ops, flush=True)
mul = {}
for g in PG.ops:
    for h in PG.ops:
        try:
            mul[g, h] = E0.cl._mul(g, h)
        except Exception as e:
            mul[g, h] = None
act = lambda g, node: (int(PG.maps[g][0][node[0]]), int(PG.kimg[g, node[0], node[1]]))
seen = set()
for node in [(a, k) for a in range(3) for k in range(P.nk)]:
    if node in seen:
        continue
    orb = {act(g, node) for g in PG.ops}; seen |= orb
    stab = [h for h in PG.ops if act(h, node) == node]
    closed = all(mul.get((x, y)) in stab for x in stab for y in stab) if all(mul.get((x, y)) is not None for x in stab for y in stab) else 'unknown'
    a0, k0 = node
    for t in P.tS:
        sl = P.kslice[t][k0]; m = sl.stop - sl.start
        if m == 0:
            continue
        D = {h: AD.phase_U(PG, h, a0, t)[sl, sl] for h in stab}
        imag = max(float(np.abs(D[h].imag).max()) for h in stab)
        D = {h: D[h].real for h in stab}
        rng = np.random.default_rng([P.n, a0, k0, t, 11])
        c = rng.standard_normal(len(stab))
        Mx = sum(ci * D[h] for ci, h in zip(c, stab))
        _, vec = np.linalg.eigh((Mx + Mx.T) / 2)
        raw = [tuple(float(vec[:, i] @ D[h] @ vec[:, i]) for h in stab) for i in range(m)]
        pats = sorted({tuple(int(round(x)) for x in p) for p in raw}, reverse=True)
        worst_round = max(max(abs(x - round(x)) for x in p) for p in raw)
        info = []
        for pat in pats:
            Pr = sum(x * D[h] for x, h in zip(pat, stab)) / len(stab)
            tr = float(np.trace(Pr)); idem = float(np.abs(Pr @ Pr - Pr).max())
            r = int(round(tr))
            R = rng.standard_normal((m, max(r, 1)))
            s = np.linalg.svd(Pr @ R, compute_uv=False) if r else np.array([1.0])
            info.append(dict(pat=pat, trace=round(tr, 6), idem=f'{idem:.1e}', r=r, cond=f'{s.min() / s.max():.1e}'))
        bad = any(float(i['idem']) > 1e-8 or float(i['cond']) < 1e-6 for i in info)
        if bad or worst_round > 1e-6:
            print(f'node {node} stab {stab} closed {closed} t={t} m={m} imag {imag:.1e} worst rounding {worst_round:.1e}: {info}', flush=True)
print('done')
