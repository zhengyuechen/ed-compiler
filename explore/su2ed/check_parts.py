#!/usr/bin/env python3
"""Per-part reduced matrices in the planned engines: with the point-group adapted part bases (three different bases)
the CPU back end or the GPU engine (fast plan, and the loop plan on GPU) gives the host prototype's product.
kagome 12 (S = 0..3) and 24 (S = 0, 1), Gamma and K = 1; relative max norm, asserts 1e-12.

    python explore/su2ed/check_parts.py cpu|gpu"""
import sys
import numpy as np
import su2ed_proto as S, su2ed_adapt as AD

backend = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
if backend == 'cpu':
    import su2ed_cpu as C
    make = lambda A1, A2, St, H, plan: C.SU2CPU(A1, A2, host=H, Stot=St, log=lambda *a: None)
    get = lambda y: y
    plans = ('fast',)
else:
    import cupy as cp, su2ed_gpu as G
    make = lambda A1, A2, St, H, plan: G.SU2GPU(A1, A2, host=H, Stot=St, plan=plan, log=lambda *a: None)
    get = lambda y: cp.asnumpy(y)
    plans = ('fast', 'loop')
worst = 0.0
for A1, A2, Ss in (((2, 0), (0, 2), (0, 1, 2, 3)), ((1, 2), (-3, 2), (0, 1))):
    E0 = S.KagomeSU2(A1, A2)
    AB = AD.AdaptedBasis(E0, log=lambda *a: None)
    Ap = AB.reduced()
    for St in Ss:
        for K in (None, 1):
            H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=E0.part, Apart=Ap)
            if H.dim == 0:
                continue
            x = np.random.default_rng(5).standard_normal(H.dim)
            yh = H.matvec(x)
            Hs = S.KagomeSU2(A1, A2, K=K, Stot=St, part=E0.part)
            ys = Hs.matvec(x)
            for plan in plans:
                E = make(A1, A2, St, H, plan)
                xin = x if backend == 'cpu' else cp.asarray(x)
                y = get(E.matvec(xin))
                d = float(np.abs(y - yh).max() / np.abs(yh).max())
                worst = max(worst, d)
                print(f'{len(A1) and E0.N} sites S={St} K={K} {plan}: dim {H.dim}, planned vs host {d:.1e} '
                      f'(adapted vs shared basis differ by {float(np.abs(ys - yh).max() / np.abs(yh).max()):.1e}, as expected)', flush=True)
                assert d < 1e-12
print(f'ok, worst {worst:.1e}')
