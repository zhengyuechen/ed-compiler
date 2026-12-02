#!/usr/bin/env python3
"""The q = 0 terms of the three pairs equal (c(0)/Nc^2)(S^2 - S_A^2 - S_B^2 - S_C^2)/... on every coupled block:
host prototype with only the q = 0 coefficients kept, against the diagonal d_b x (kagome 12, 18b, 24; S = 0..2;
every momentum; shared and adapted part bases).  d_b = (c0 / (2 Nc^2)) [S(S+1) - sum_a S_a(S_a+1)], c0 = sum of the
bonds' J of one pair (equal for the three pairs)."""
import numpy as np
import su2ed_proto as S, su2ed_adapt as AD
CL = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2))}
worst = 0.0
for name, (A1, A2) in CL.items():
    E0 = S.KagomeSU2(A1, A2); P = E0.part
    Ap = AD.AdaptedBasis(E0, log=lambda *x: None).reduced()
    for St in (0, 1, 2):
        for K in range(P.nk):
            for basis in ('shared', 'adapted'):
                H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=Ap if basis == 'adapted' else None)
                if H.dim == 0:
                    continue
                c0 = {pr: complex(H.coef[pr][P.zero]) for pr in H.coef}
                assert max(abs(v - c0[(0, 1)]) for v in c0.values()) < 1e-12 and abs(c0[(0, 1)].imag) < 1e-12
                cz = c0[(0, 1)].real
                for pr in H.coef:                       # keep only q = 0
                    m = np.zeros_like(H.coef[pr]); m[P.zero] = H.coef[pr][P.zero]; H.coef[pr] = m
                x = np.random.default_rng(1).standard_normal(H.dim)
                y = H.matvec(x)
                Nc = P.n; tS = H.tS
                d = np.zeros(H.dim)
                for lab, sh, o in H.blocks:
                    s_tot = tS / 2 * (tS / 2 + 1); s_parts = sum(lab[a][0] / 2 * (lab[a][0] / 2 + 1) for a in range(3))
                    d[o:o + int(np.prod(sh))] = cz / (2 * Nc * Nc) * (s_tot - s_parts)
                err = float(np.abs(y - d * x).max() / max(np.abs(y).max(), 1e-300))
                worst = max(worst, err)
                assert err < 1e-12, (name, St, K, basis, err)
    print(f'{name}: q = 0 part = diagonal (S^2 - sum S_a^2) to {worst:.1e} (c0 = {cz:.6f}, Nc = {P.n})', flush=True)
print(f'ok, worst {worst:.1e}')
