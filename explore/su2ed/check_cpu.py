#!/usr/bin/env python3
"""CPU back end (su2ed_cpu) against the host prototype (su2ed_proto) for S = 0..3 on kagome 12 (Gamma and K=1) and S = 0, 1
on 24: relative max-norm difference of one product; asserts 1e-12."""
import numpy as np
import su2ed_cpu as C, su2ed_proto as S
worst = 0.0
for A1, A2, Ss in (((2, 0), (0, 2), (0, 1, 2, 3)), ((1, 2), (-3, 2), (0, 1))):
    for St in Ss:
        for K in (None, 1):
            Eh = S.KagomeSU2(A1, A2, K=K, Stot=St)
            if Eh.dim == 0:
                continue
            x = np.random.default_rng(3).standard_normal(Eh.dim)
            yh = np.real(Eh.matvec(x.astype(Eh.dtype)))
            for ta_, bo in ((False, False), (False, True), (True, False), (True, True)):
                C.SU2CPU.transpose_a = ta_
                E = C.SU2CPU(A1, A2, K=K, Stot=St, log=lambda *a: None)
                E.by_output = bo
                y = E.matvec(x)
                d = np.abs(y - yh).max() / max(1e-300, np.abs(yh).max()); worst = max(worst, d)
                print(f'{A1},{A2} S={St} K={K} dim={Eh.dim} transpose_a={ta_} by_output={bo}: |cpu-host| {d:.1e}', flush=True)
print(f'check_cpu: worst {worst:.1e}'); assert worst < 1e-12; print('check_cpu: ok')
