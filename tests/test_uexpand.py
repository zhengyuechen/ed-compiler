#!/usr/bin/env python3
"""edc.umps.block.optimal_expand (subspace expansion as MPSKit's OptimalExpand) on kagome YC4, D = 16 sectors.  Needs a GPU.

1. block_uniform with shift = 1 (pairs (1, 2), (3, 0)) keeps the state: energy per cell to 1e-10.
2. The expanded state is the same state: energy per cell to 1e-10; A_L isometric and A_L C = A_C (the new A_L columns
   are orthonormal and orthogonal to the old ones; C, A_C are zero on the new states).
3. VUMPS from the expanded state against VUMPS from the noise-grown state (umps.Uniform.grow) at the same sector sizes:
   iterations to the gauge error 1e-9 and final energies, printed; the expanded start must end no higher than the
   grown start (+1e-9 per cell)."""
import sys, os, time, copy
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(here, 'src')); sys.path.insert(0, os.path.join(here, 'explore', 'kagome_inf'))
import numpy as np
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.block as ub
import umps
from yc_uniform import sym_dims

c = 2
lat = ed.kagome_cylinder(9, c); m9 = ed.Model(lat); E, eng, info = ed.ground_state(m9, 16, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, 8+a), c) for a in range(4)]
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); geo = ug.Geometry(m5, 4, r0=4)
u = umps.Uniform.random(cell, dims, seed=3); u.vumps(tol=1e-10, maxit=600)
g = ug.UniformGPU(geo, u.dims).from_host(u); g.environments(tol=1e-13)
print(f'YC4 background, D = {max(sum(d.values()) for d in u.dims)}: {g.e/12:.10f} per spin', flush=True)
mA = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(7, c, tail=True), start=1))
merged = {0: (umps.Cell(ed, mA, [2, 3]), ug.Geometry(mA, 2, r0=2)), 1: (umps.Cell(ed, mB, [3, 4]), ug.Geometry(mB, 2, r0=3))}

# ---- 1. shifted pairing
for shift, (cellX, geoX) in merged.items():
    uX = ub.block_uniform(u, cellX, shift); gX = ug.UniformGPU(geoX, uX.dims).from_host(uX); gX.environments(tol=1e-13); iso, ac = ub.gauge_errors(uX)
    print(f'pairing {shift}: energy per cell {gX.e:.12f} (original {g.e:.12f}, difference {abs(gX.e-g.e):.1e}); |A_L^T A_L - 1| {iso:.1e}, |A_L C - A_C| {ac:.1e}', flush=True)
    assert abs(gX.e - g.e) < 1e-10 and iso < 1e-12

# ---- 2. the expanded state
t0 = time.perf_counter(); v, dirs, add = ub.optimal_expand(u, merged, extra={b: sum(u.dims[b].values()) for b in range(4)}, c=c); te = time.perf_counter()-t0
iso, ac = ub.gauge_errors(v); gv = ug.UniformGPU(geo, v.dims).from_host(v); gv.environments(tol=1e-13)
print(f'expanded ({te:.1f} s): bond dimensions {[sum(d.values()) for d in u.dims]} -> {[sum(d.values()) for d in v.dims]}; energy per cell {gv.e:.12f} (difference {abs(gv.e-g.e):.1e}); '
      f'|A_L^T A_L - 1| {iso:.1e}, |A_L C - A_C| {ac:.1e}', flush=True)
for b in range(4):
    s_top = sorted((float(r['s'][0]) for r in dirs[b]['x'].values() if len(r['s'])), reverse=True)[:3]
    print(f'   bond {b}: new states {sum(add[b].values())} in {sum(1 for k in add[b].values() if k)} labels; largest projected gradients {", ".join(f"{x:.2e}" for x in s_top)}', flush=True)
assert abs(gv.e - g.e) < 1e-10 and iso < 1e-12 and ac < 1e-8

# ---- 3. VUMPS from the expanded state against the noise-grown state
w = copy.deepcopy(u); w.grow(v.dims)
for name, st in (('optimal expansion', v), ('noise (grow)', w)):
    h = ug.UniformGPU(geo, st.dims).from_host(st); t0 = time.perf_counter(); h.vumps(tol=1e-9, maxit=1500)
    print(f'{name}: {len(h.history)} VUMPS iterations to gauge error {h.history[-1]["error"]:.1e}, {time.perf_counter()-t0:.1f} s; energy per spin {h.e/12:.12f}', flush=True)
    if name.startswith('optimal'):
        e_opt = h.e
    else:
        e_noise = h.e
assert e_opt <= e_noise + 1e-9, (e_opt, e_noise)
print('test_uexpand: all checks passed')
