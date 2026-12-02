#!/usr/bin/env python3
"""Adapted part bases (su2ed_adapt): (1) every point operation is a signed permutation on every part and spin
(kagome 12, 18b, 24, 36d, 42b parts); (2) the per-part reduced matrices give the same spectra as the shared basis
(kagome 12 every momentum, S = 0, 1, 2, dense; 18b every momentum S = 0, 1, dense)."""
import sys, time
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD

CL = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)), '36d': ((2, 2), (-2, 4)),
      '42b': ((2, 3), (-4, 1)), '48': ((4, 0), (0, 4))}
names = sys.argv[1].split(',') if len(sys.argv) > 1 else ['12', '18b', '24', '36d']
dense_for = {'12': (0, 1, 2), '18b': (0, 1)}
for name in names:
    A1, A2 = CL[name]
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=0)
    PG = PGm.PointGroup(E0, log=lambda *x: None)
    AB = AD.AdaptedBasis(E0, PG)
    P = E0.part
    nm, nsign = 0, 0
    for g in PG.ops:
        for a in range(3):
            for t in P.tS:
                perm, sign = AB.monomial(g, a, t)
                nm += 1; nsign += int(np.sum(sign < 0))
    st = {}
    for orb in AB.orbits:
        st[len(orb['stab'])] = st.get(len(orb['stab']), 0) + 1
    print(f'{name}: {len(PG.ops)} point operations, {len(AB.orbits)} node orbits (stabiliser sizes {dict(sorted(st.items()))}); '
          f'{nm} part actions all signed permutations ({nsign} minus signs); {time.time() - t0:.1f} s', flush=True)
    Apart = AB.reduced()
    for St in dense_for.get(name, ()):
        worst, n = 0.0, 0
        for K in range(P.nk):
            E = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P)
            if E.dim == 0:
                continue
            EA = AD.KagomeSU2A(A1, A2, K=K, Stot=St, part=P, Apart=Apart)
            H, HA = E.dense(), EA.dense()
            assert np.abs(HA - HA.T).max() < 1e-12
            ev, evA = np.linalg.eigvalsh(H), np.linalg.eigvalsh(HA)
            worst = max(worst, float(np.abs(ev - evA).max())); n += E.dim
        print(f'{name} S={St}: spectra of all momenta (total dim {n}) equal to {worst:.1e}', flush=True)
        assert worst < 1e-10
print('ok')
