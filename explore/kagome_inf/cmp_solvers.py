#!/usr/bin/env python3
"""Eigen solvers of edc_uexc_gpu: thick-restart Lanczos (lowest_thick) against the restart-from-one-Ritz-vector solver.

    cmp_solvers.py ENGINE_DIR [state.pkl merged=0|1 cases=Sz:K:p,... cycle=0 maxit=900]

1. Random Hermitian matrices (real and complex, n = 3000, a cluster of close low levels), cycle 12: the three lowest
   levels against numpy eigh (must agree to 1e-9).
2. With a state: the same excitation problem with both solvers (same Lanczos cycle: from the 8 GB budget, or cycle=);
   levels, operator products, residuals, time."""
import sys, os, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_uexc_gpu as xg

rng = np.random.default_rng(4)
for cplx in (False, True):
    n = 3000; A = rng.standard_normal((n, n)) + (1j*rng.standard_normal((n, n)) if cplx else 0); A = (A + A.conj().T)/np.sqrt(8*n)
    A[np.arange(n), np.arange(n)] += np.linspace(0, 4, n)                     # spread spectrum with a dense low end
    ev = np.linalg.eigvalsh(A)[:3]; Ad = cp.asarray(A); dt = np.complex128 if cplx else np.float64
    t0 = time.perf_counter(); w, X, info = xg.lowest_thick(lambda v: Ad @ v, n, 3, dt, tol=1e-10, maxit=20000, cycle=12); t1 = time.perf_counter()-t0
    w2, _, info2 = xg.lowest(lambda v: Ad @ v, n, 3, dt, tol=1e-10, maxit=20000, cycle=12)
    d = float(np.abs(np.sort(w) - ev).max()); d2 = float(np.abs(np.sort(w2) - ev).max())
    print(f'random {"complex" if cplx else "real"} n = {n}, cycle 12: thick {info[0]["applications"]} products, error {d:.1e} ({t1:.1f} s);  '
          f'one-vector restart {sum(i["applications"] for i in info2)} products, error {d2:.1e}', flush=True)
    assert d < 1e-9, d

if len(sys.argv) > 2:
    import edc_dmrg as ed, edc_umps_gpu as ug, edc_ublock as ub, umps, big_layers
    kw = dict(a.split('=', 1) for a in sys.argv[3:]); merged = kw.get('merged', '0') == '1'; maxit = int(kw.get('maxit', 900))
    cases = [tuple(float(x) for x in s.split(':')) for s in kw.get('cases', '1:0:0').split(',')]
    st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
    u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    if merged:
        big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3])
        uB = ub.block_uniform(u, cellB); g = ug.UniformGPU(ug.Geometry(mB, 2, r0=2), uB.dims).from_host(uB); del uB
    else:
        g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims']).from_host(u)
    g.environments(tol=1e-12); g.drop_batched(); del u
    for dS, K, pn in cases:
        ex = xg.ExcitationGPU(g, (int(dS), int(K)))
        for method in ('lanczos2', 'thick'):
            cp.get_default_memory_pool().free_all_blocks(); kw2 = dict(cycle=int(kw['cycle'])) if kw.get('cycle') else {}
            w, _, info = ex.lowest(pn*np.pi, k=2, tol=1e-7, maxit=maxit, method=method, **kw2)
            res = [lv['residual'] for lv in sorted(info['levels'], key=lambda d: d['level'])]
            print(f'{"merged" if merged else "one layer"} D = {max(int(b.dims.sum()) for b in g.bond[:g.L])}, S_z = {int(dS)}, K = {int(K)}, p = {pn:.2f} pi, {method}: '
                  + ', '.join(f'{x:.7f}' for x in np.sort(w)) + f'   ({ex.n} numbers, cycle {info["lanczos_cycle"]}, {info["applications"]} products, residuals '
                  + ', '.join(f'{r:.0e}' for r in res) + f', {info["seconds"]:.0f} s)', flush=True)
        del ex
print('cmp_solvers: done')
