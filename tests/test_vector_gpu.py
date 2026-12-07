#!/usr/bin/env python3
"""edc.ed.gpu: the record of a Lanczos run (review, 2026-11-25: a run stopped at maxit must never leave the previous
run's record for ground_state_vector to replay).

    python test_vector_gpu.py

Kagome tori 18b (S_z = 0, 48,620 states) and 24 (S_z = 0, 2,704,156 states), plain S_z sector, no symmetry:
1. a converged run is recorded with its seed, converged = True; the replayed vector has the energy of the CPU engine
   (edc.Engine product, its own C Lanczos) to 1e-11;
2. a run stopped at maxit right after it leaves its own record (seed, converged = False, iterations = maxit);
3. no record (the last run raised or never ran): ground_state_vector refuses instead of replaying an old run."""
import time, sys, os
import numpy as np, cupy as cp
import edc, edc.ed.gpu as eg
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'explore', 'kagome_gap', 'torus'))
from torus_geom import torus

t0 = time.time()
for vec in (((2, -2), (-2, -1)), ((1, 2), (-3, 2))):
    t = torus(*vec); N = t['N']; m = edc.SpinHalfModel(N)
    for i, j, _ in t['bonds']:
        m.heisenberg(i, j, 1.0)
    g = eg.GPUEngine(m, N//2); Ec = edc.Engine(m, N//2).ground_energy(tol=1e-13)[0]
    g.ground_energy(tol=1e-12, seed=42); L = g._lanczos
    assert L['seed'] == 42 and L['converged'] is True, L                                            # 1
    psi, E, r = eg.ground_state_vector(g); assert abs(E - Ec) < 1e-11*abs(E), (E, Ec)
    g.ground_energy(tol=1e-12, seed=7, maxit=5)                                                      # 2
    assert g._lanczos['seed'] == 7 and g._lanczos['converged'] is False and g._lanczos['iterations'] == 5, g._lanczos
    g._lanczos = None                                                                                # 3
    try:
        eg.ground_state_vector(g); raise SystemExit('a missing record was replayed')
    except RuntimeError:
        pass
    print(f'{t["name"]}: dim {g.dim}; converged run recorded with its seed, E - E_cpu {E - Ec:.1e} (replay residual {r:.1e}); maxit run recorded as its own; no record refused', flush=True)
print(f'all GPU record tests passed in {time.time() - t0:.0f} s')
