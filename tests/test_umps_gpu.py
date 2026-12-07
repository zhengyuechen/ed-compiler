#!/usr/bin/env python3
"""edc.umps.vumps (VUMPS on the GPU) against the numpy reference explore/kagome_inf/umps.py.  Needs a GPU.

    test_umps_gpu.py [-yc8]

1. Two-leg ladder (J_perp = J_leg = 1), sector sizes of the finite engine at D = 16: the numpy VUMPS state is copied to
   the device; the device environments give the same energy per cell (1e-11); H_AC and H_C of the device (engine
   products, H_C = A_L^T H_AC A_L, and H_C directly from the environments) agree with the numpy block forms on random tensors (relative 1e-12); device VUMPS from the
   numpy random start reaches the numpy energy (1e-9).
2. Kagome YC4, sector sizes of the finite engine at D = 32 (9 rings): the same three checks, and VUMPS from the start
   that reached -0.446522740 per spin in the numpy run.
3. (-yc8) Kagome YC8: device VUMPS at the sector sizes of D = 30, 60, 120 (7 rings), grown stage by stage; time per
   iteration and peak device memory, energy per spin against the numpy run at D = 30 when it exists."""
import sys, os, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(here, 'src')); sys.path.insert(0, os.path.join(here, 'explore', 'kagome_inf'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import umps
from test_umps import ladder


def compare(model, layers, dims, seed, maxit_np, tol_np, label, e_ref=None):
    cell = umps.Cell(ed, model, layers); L = len(layers); geo = ug.Geometry(model, L, r0=layers[0]); nsp = sum(cell.nspin)
    u = umps.Uniform.random(cell, dims, seed=seed); start = umps.Uniform.random(cell, dims, seed=seed)
    t0 = time.perf_counter(); u.vumps(tol=tol_np, maxit=maxit_np); tn = time.perf_counter()-t0; u.environments(tol=1e-13)     # vumps leaves them at 1e-3 of its tolerance
    g = ug.UniformGPU(geo, u.dims).from_host(u); e = g.environments(tol=1e-13)
    print(f'{label}: numpy VUMPS {u.e/nsp:.12f} per spin ({len(u.history)} iterations, {tn:.1f} s, last error {u.history[-1]["error"]:.1e}); device environments of the same state {e/nsp:.12f}; '
          f'difference {abs(e-u.e):.1e}', flush=True); assert abs(e-u.e) < 1e-11*max(1.0, abs(u.e))
    rng = np.random.default_rng(3); worst_ac = worst_c = 0.0
    for l in range(L):
        x = {k: rng.standard_normal(v.shape) for k, v in u.AC[l].items()}; H = g.product(l); y_np = u.h_ac(l, x); y_dev = g._blocks(l, H.apply(g._flat(l, x)))
        worst_ac = max(worst_ac, max(float(np.abs(y_np[k]-y_dev[k]).max()) for k in x)/max(float(np.abs(y_np[k]).max()) for k in x))
        n1 = (l+1) % L; c = {k: rng.standard_normal(v.shape) for k, v in u.C[n1].items()}; z_np = u.h_c(n1, c); z_dev = g._cblocks(n1, g.hc_apply(l, H, g._cflat(n1, c)))
        worst_c = max(worst_c, max(float(np.abs(z_np[k]-z_dev[k]).max()) for k in c)/max(float(np.abs(z_np[k]).max()) for k in c))
        z_dir = g._cblocks(n1, g.hc_direct(n1, g._cflat(n1, c))); worst_c = max(worst_c, max(float(np.abs(z_np[k]-z_dir[k]).max()) for k in c)/max(float(np.abs(z_np[k]).max()) for k in c))
    bw = 0.0; rng2 = cp.random.default_rng(4)                          # batched transfer steps against the per-label loops
    for l in range(L):
        g.BTL[l].load(g.AL[l], g.T[l].m2u(g.AL[l])); g.BTR[l].load(g.AR[l], g.T[l].m2u(g.AR[l]))
        X = rng2.standard_normal(int(g.coff[l][-1])); a = g.BTL[l].apply(X); b = g._tl(l, g.AL[l], X); bw = max(bw, float(cp.abs(a-b).max())/float(cp.abs(b).max()))
        Y = rng2.standard_normal(int(g.coff[(l+1) % L][-1])); a = g.BTR[l].apply(Y); b = g._tr(l, g.AR[l], Y); bw = max(bw, float(cp.abs(a-b).max())/float(cp.abs(b).max()))
    assert bw < 1e-13, bw
    print(f'   H_AC device vs numpy, largest difference relative to the largest entry: {worst_ac:.1e}; H_C {worst_c:.1e}; batched transfer steps against the loops {bw:.0e}', flush=True); assert worst_ac < 1e-12 and worst_c < 1e-12
    g2 = ug.UniformGPU(geo, u.dims).from_host(start); t0 = time.perf_counter(); g2.vumps(tol=tol_np, maxit=maxit_np); td = time.perf_counter()-t0
    print(f'   device VUMPS from the same start: {g2.e/nsp:.12f} per spin ({len(g2.history)} iterations, {td:.1f} s, last error {g2.history[-1]["error"]:.1e}, peak device memory {g2.peak_gb:.2f} GB); '
          f'difference to numpy {abs(g2.e-u.e)/nsp:.1e} per spin' + (f'; reference {e_ref:.9f}' if e_ref is not None else ''), flush=True)
    assert abs(g2.e-u.e)/nsp < 1e-9 or (e_ref is not None and abs(g2.e/nsp-e_ref) < 1e-8)
    return g2


# ---- 1. ladder
Lx = 40; m = ed.Model(ladder(Lx, 1.0, 1.0)); E, eng, info = ed.ground_state(m, 16, nup=Lx, K=0, seed=0)
dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
compare(m, [2, 3], dims, 1, 300, 1e-10, 'ladder, D = 16 sectors')

# ---- 2. kagome YC4
from yc_uniform import sym_dims
lat = ed.kagome_cylinder(9, 2); m = ed.Model(lat); E, eng, info = ed.ground_state(m, 32, K=0, seed=0); mid = 8
dims = [sym_dims(umps.dims_from_finite(eng, mid+a), 2) for a in range(4)]
m5 = ed.Model(ed.kagome_cylinder(5, 2))
compare(m5, [4, 5, 6, 7], dims, 2, 500, 1e-8, 'kagome YC4, D = 32 sectors', e_ref=-0.446522740)

# ---- 3. kagome YC8 timing
if '-yc8' in sys.argv:
    lat = ed.kagome_cylinder(7, 4); m7 = ed.Model(lat); m5 = ed.Model(ed.kagome_cylinder(5, 4)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); geo = ug.Geometry(m5, 4, r0=4); g = None
    for D in (30, 60, 120):
        E, eng, info = ed.ground_state(m7, D, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, 4+a), 4) for a in range(4)]
        if g is None:
            u = umps.Uniform.random(cell, dims, seed=2)
        else:
            u = g.to_host(cell); u.grow(dims)
        g = ug.UniformGPU(geo, u.dims).from_host(u); t0 = time.perf_counter(); g.vumps(tol=1e-7, maxit=400); td = time.perf_counter()-t0
        h = g.history; print(f'YC8, D = {D} sectors (bond dimensions {[int(b.dims.sum()) for b in g.bond[:4]]}): {g.e/24:.9f} per spin, {len(h)} iterations, error {h[-1]["error"]:.1e}, '
                             f'{td:.0f} s ({td/len(h):.2f} s per iteration), peak device memory {g.peak_gb:.2f} GB', flush=True)
print('edc_umps_gpu: tests passed')
