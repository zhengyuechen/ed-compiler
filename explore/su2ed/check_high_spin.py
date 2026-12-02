#!/usr/bin/env python3
"""Products for total spin S = 0..3 on kagome 12 and 18b: fast plan and loop plan (GPU) against the host prototype
(su2ed_proto.KagomeSU2.matvec), at Gamma and at one other momentum.  One GPU.  Prints one line per case and asserts
agreement to 1e-12 (relative max norm)."""
import sys
import numpy as np, cupy as cp
import su2ed_gpu as G, su2ed_proto as S
worst = 0.0
for A1, A2 in (((2, 0), (0, 2)), ((2, 1), (-1, 2))):
    for St in (0, 1, 2, 3):
        for K in (None, 1):
            Eh = S.KagomeSU2(A1, A2, K=K, Stot=St)
            if Eh.dim == 0:
                continue
            x = np.random.default_rng(7).standard_normal(Eh.dim)
            yh = np.real(Eh.matvec(x.astype(Eh.dtype)))
            r = {}
            for plan in ('fast', 'loop'):
                E = G.SU2GPU(A1, A2, K=K, Stot=St, plan=plan, log=lambda *a: None)
                r[plan] = cp.asnumpy(E.matvec(cp.asarray(x))); del E
                cp.get_default_memory_pool().free_all_blocks()
            sc = max(1e-300, np.abs(yh).max())
            df, dl = np.abs(r['fast'] - yh).max() / sc, np.abs(r['loop'] - yh).max() / sc
            worst = max(worst, df, dl)
            print(f'{A1},{A2} S={St} K={K} dim={Eh.dim}: |fast-host| {df:.1e}  |loop-host| {dl:.1e}', flush=True)
print(f'check_high_spin: worst {worst:.1e}', flush=True)
assert worst < 1e-12
print('check_high_spin: ok')
