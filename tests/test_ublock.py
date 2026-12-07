#!/usr/bin/env python3
"""edc.umps.block (layers merged in pairs) on kagome YC4, sector sizes of D = 16.  Needs a GPU.

1. block_uniform keeps the state: merged A_L isometric and A_L C = A_C to 1e-12; energy per cell from the GPU
   environments on the merged lattice equal to the original to 1e-10.
2. numpy reference uexc.py on the merged lattice against edc.umps.excitations on the merged lattice (S_z = +1, K = 0, 1, p = 0, pi):
   the GPU code on merged layer kinds.
3. Merged B against single-layer B on the same state: every merged level at most the single-layer level of the same
   index (the merged ansatz holds the single-layer one); the differences are printed."""
import sys, os, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(here, 'src')); sys.path.insert(0, os.path.join(here, 'explore', 'kagome_inf'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import edc.umps.block as ub
import umps, uexc
from yc_uniform import sym_dims

lat = ed.kagome_cylinder(9, 2); m9 = ed.Model(lat); E, eng, info = ed.ground_state(m9, 16, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, 8+a), 2) for a in range(4)]
m5 = ed.Model(ed.kagome_cylinder(5, 2)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform.random(cell, dims, seed=3); u.vumps(tol=1e-10, maxit=600); u.environments(tol=1e-13)
print(f'YC4 background, D = 16 sectors: {u.e/12:.10f} per spin, error {u.history[-1]["error"]:.1e}', flush=True)

# ---- 1. the merged state
mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, 2, tail=True))); cellB = umps.Cell(ed, mB, [2, 3])
t0 = time.perf_counter(); uB = ub.block_uniform(u, cellB); iso, ac = ub.gauge_errors(uB)
print(f'merged state ({time.perf_counter()-t0:.2f} s): |A_L^T A_L - 1| {iso:.1e}, |A_L C - A_C| {ac:.1e}', flush=True); assert iso < 1e-12 and ac < 1e-10, (iso, ac)
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), u.dims).from_host(u); g.environments(tol=1e-13)
gB = ug.UniformGPU(ug.Geometry(mB, 2, r0=2), uB.dims).from_host(uB); gB.environments(tol=1e-13)
print(f'energy per cell: original {g.e:.12f}, merged {gB.e:.12f}, difference {abs(g.e-gB.e):.1e}', flush=True); assert abs(g.e - gB.e) < 1e-10
uB.environments(tol=1e-13)

# ---- 2. numpy reference on the merged lattice
worst = 0.0
for sigma, p in (((1, 0), 0.0), ((1, 1), 0.0), ((1, 0), np.pi), ((1, 1), np.pi)):
    wn, _ = uexc.Excitation(uB, sigma).lowest(p, k=2, tol=1e-10); wg, _, _ = xg.ExcitationGPU(gB, sigma).lowest(p, k=2, tol=1e-10)
    d = float(np.abs(np.sort(wn) - np.sort(wg)).max()); worst = max(worst, d)
    print(f'merged lattice, sigma = {sigma}, p = {p/np.pi:.0f} pi: numpy {wn[0]:.10f}, {wn[1]:.10f}; GPU {wg[0]:.10f}, {wg[1]:.10f}; difference {d:.1e}', flush=True)
assert worst < 1e-7, worst

# ---- 3. merged B against single-layer B
for sigma, p in (((1, 0), 0.0), ((1, 1), 0.0), ((1, 0), np.pi), ((1, 1), np.pi), ((0, 1), 0.0)):
    w1, _, i1 = xg.ExcitationGPU(g, sigma).lowest(p, k=3, tol=1e-10); w2, _, i2 = xg.ExcitationGPU(gB, sigma).lowest(p, k=3, tol=1e-10)
    w1 = np.sort(w1); w2 = np.sort(w2)
    print(f'sigma = {sigma}, p = {p/np.pi:.0f} pi: one layer ' + ', '.join(f'{x:.8f}' for x in w1) + ';  merged pair ' + ', '.join(f'{x:.8f}' for x in w2)
          + f';  lowered by ' + ', '.join(f'{a-b:.2e}' for a, b in zip(w1, w2)), flush=True)
    assert np.all(w2 <= w1 + 1e-8), (w1, w2)
print('test_ublock: all checks passed')
