#!/usr/bin/env python3
"""CPU back end (su2ed_cpu) against the host prototype (su2ed_proto) for S = 0..3 on kagome 12 (Gamma and K=1) and S = 0, 1
on 24: relative max-norm difference of one product; asserts 1e-12."""
import numpy as np
import os
import su2ed_cpu as C, su2ed_proto as S
if os.environ.get('SU2CPU_SMALL'):
    C.SU2CPU.small = int(os.environ['SU2CPU_SMALL'])
worst = 0.0
for A1, A2, Ss in (((2, 0), (0, 2), (0, 1, 2, 3)), ((1, 2), (-3, 2), (0, 1))):
    for St in Ss:
        for K in (None, 1):
            Eh = S.KagomeSU2(A1, A2, K=K, Stot=St)
            if Eh.dim == 0:
                continue
            x = np.random.default_rng(3).standard_normal(Eh.dim)
            yh = np.real(Eh.matvec(x.astype(Eh.dtype)))
            for ta_ in (False, True):
                C.SU2CPU.transpose_a = ta_
                E = C.SU2CPU(A1, A2, K=K, Stot=St, log=lambda *a: None)
                for mode in ('colours', 'by_output', 'fused', 'fused_tiles', 'fused_rows'):
                    E.by_output, E.fused_steps = mode == 'by_output', mode in ('fused', 'fused_tiles', 'fused_rows')
                    E.tile_bytes = 64 if mode == 'fused_tiles' else C.SU2CPU.tile_bytes      # tiny tiles: every tile path runs
                    E.rows_bytes = 0 if mode == 'fused_tiles' else (1 if mode == 'fused_rows' else C.SU2CPU.rows_bytes)  # 1: one row group per tile
                    y = E.matvec(x)
                    d = np.abs(y - yh).max() / max(1e-300, np.abs(yh).max()); worst = max(worst, d)
                    print(f'{A1},{A2} S={St} K={K} dim={Eh.dim} transpose_a={ta_} {mode}: |cpu-host| {d:.1e}', flush=True)
print(f'check_cpu: worst {worst:.1e}'); assert worst < 1e-12; print('check_cpu: ok')
