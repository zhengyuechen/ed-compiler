#!/usr/bin/env python3
"""Vectorised plan (_plan_fast) against the loop plan (_plan): same product to rounding, plan times.  One GPU."""
import sys, time
import numpy as np, cupy as cp
import su2ed_gpu as G
cases = [((1, 2), (-3, 2), 0), ((1, 2), (-3, 2), 1), ((2, 1), (-2, 4), 0), ((2, 1), (-2, 4), 1), ((2, 2), (-2, 4), 0)]
for A1, A2, St in cases:
    for K in (None, 1):
        out = {}
        for plan in ('loop', 'fast'):
            t0 = time.time(); E = G.SU2GPU(A1, A2, K=K, Stot=St, plan=plan, log=lambda *a: None); tp = time.time() - t0
            x = cp.asarray(np.random.default_rng(5).standard_normal(E.dim)); y = E.matvec(x); cp.cuda.runtime.deviceSynchronize()
            t1 = time.time(); E.matvec(x, y); cp.cuda.runtime.deviceSynchronize(); tm = time.time() - t1
            out[plan] = (cp.asnumpy(y), tp, tm, sum(len(c2) for _, _, c2 in E.exe)); del E
            cp.get_default_memory_pool().free_all_blocks()
        d = np.abs(out['fast'][0] - out['loop'][0]).max() / np.abs(out['loop'][0]).max()
        print(f'{A1},{A2} S={St} K={K}: |fast - loop| {d:.1e}; plan {out["loop"][1]:.1f} s -> {out["fast"][1]:.1f} s; '
              f'product {out["loop"][2]:.4f} / {out["fast"][2]:.4f} s; stage-2 calls {out["loop"][3]} / {out["fast"][3]}', flush=True)
        assert d < 1e-13
print('check_plan: ok')
