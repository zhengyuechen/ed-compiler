#!/usr/bin/env python3
"""Kagome gap stage 4.4: what the left-end-lengthened states keep outside the eleven-state space (old nine +
F, F') and how the second stretch L2 is rebuilt from the first-stretch states L1, R1 and N.  Run in physics/sz_cut on
szritz_128_K1_15.json.  The space span{L1, R1, N} is fixed here before the third stretch is read."""
import json, numpy as np
T = json.load(open('szritz_128_K1_15.json')); n = T['names']; S = np.array(T['S']); k = len(n); ix = n.index
W = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in T['W']]; left = np.concatenate([[0], np.cumsum(T['layer_sizes'])])
F, Fm, R2, L2, R1, L1, N = ix('o128_B2_4690313'), ix('o128_B2_4690313_M'), ix('t128_BendR2_4697350'), ix('t128_BendL2_4697351'), ix('t128_BendR_4689401'), ix('t128_BendL_4689402'), ix('t128_B_4685286')
old9 = list(range(9)); el = old9 + [F, Fm]
def rem(idx, a): c = np.zeros(k); c[a] = 1; c[idx] -= np.linalg.solve(S[np.ix_(idx, idx)], S[idx, a]); return c, float(c @ S @ c)
def w(idx, a): b = S[idx, a]; return float(b @ np.linalg.solve(S[np.ix_(idx, idx)], b))
szl = lambda r: sum((m - left[r]/2.0)*M for m, M in W[r].items())
half = (szl(10) + szl(11))/2; c32 = szl(13) - szl(8); rs = {}
for nm, a in (('L1', L1), ('L2', L2), ('R2', R2)):
    c, w11 = rem(el, a); rs[nm] = c/np.sqrt(w11); v = rs[nm]; print(f'{nm}: outside nine {100*rem(old9, a)[1]:.6f} %  outside eleven {100*w11:.6f} %  remainder: left half {v @ half @ v:.6f}  central 32 {v @ c32 @ v:.6f}')
print('overlap of the L1, L2 remainders', abs(rs['L1'] @ S @ rs['L2']))
w1 = w([L1], L2); print('L2 on L1: %.6f %%' % (100*w1))
for nm, idx in (("F,F'", [F, Fm]), ('N', [N]), ('R1', [R1]), ('R1,N', [R1, N])):
    t = w([L1] + idx, L2); print(f'L1 + {nm}: {100*t:.6f} %   share of the part outside L1: {100*(t - w1)/(1 - w1):.6f} %')
