#!/usr/bin/env python3
"""Timing profile of one application of the excitation Hamiltonian (uexc.Excitation.apply) on an infinite YC cylinder.

    prof_uexc.py ENGINE_DIR c D [rings=5] [maxit=40]

The background is only iterated `maxit` times (the timing does not need a converged state)."""
import sys, os, time, cProfile, pstats
here = os.path.dirname(os.path.abspath(__file__)); V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import edc_dmrg as ed, umps, uexc
from yc_uniform import sym_dims
c = int(sys.argv[2]); D = int(sys.argv[3]); kw = dict(a.split('=') for a in sys.argv[4:]); rings = int(kw.get('rings', 5)); maxit = int(kw.get('maxit', 40))
lat = ed.kagome_cylinder(rings, c); model = ed.Model(lat); cell = umps.Cell(ed, model, [0, 1, 2, 3]); mid = 4*((model.n//2)//4)
E, eng, info = ed.ground_state(model, D, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, mid+a), c) for a in range(4)]
psi = umps.Uniform.random(cell, dims, seed=2); t0 = time.perf_counter(); psi.vumps(tol=1e-5, maxit=maxit); print(f'{lat.name}: bond dimensions {[sum(d.values()) for d in psi.dims]}, blocks per layer {[len(psi.keys(l)) for l in range(4)]}; {len(psi.history)} VUMPS iterations in {time.perf_counter()-t0:.0f} s', flush=True)
for K in (0, 1):
    ex = uexc.Excitation(psi, (1, K)); rng = np.random.default_rng(0); x = rng.standard_normal(ex.n)+0j; t0 = time.perf_counter(); y = ex.apply(x, 0.3); dt = time.perf_counter()-t0
    z = rng.standard_normal(ex.n)+0j; herm = abs(np.vdot(z, y)-np.conj(np.vdot(x, ex.apply(z, 0.3))))/abs(np.vdot(z, y))
    print(f'K = {K}: {ex.n} parameters, one application {dt:.2f} s, Hermiticity <z|Hx> - <x|Hz>* relative {herm:.1e}', flush=True)
pr = cProfile.Profile(); pr.enable(); ex.apply(x, 0.3); pr.disable(); pstats.Stats(pr).sort_stats('cumulative').print_stats(16)
