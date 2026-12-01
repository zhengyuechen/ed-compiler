#!/usr/bin/env python3
"""Direct check of ExcitationGPU.apply at complex momentum: the same real vector x (projected
on the tangent space) applied once as a real array and once as an explicit complex array, full outputs compared,
imaginary parts included.  Also: Hermiticity of the complex map, <u, A v> against <A u, v> for random complex u, v.

    apply_check.py ENGINE_DIR

Systems as in test_uexc_gpu.py: ladder J_leg = 0.3 (D = 16 sectors), sigma = (1, 1), p = 0.4 pi; kagome YC4 (D = 16
sectors), sigma = (1, 1) at p = 0.5 pi, sigma = (1, 0) at p = 0.4 pi, trivial sector (0, 0) at p = 0.4 pi; and p = 0, pi
(real momenta, where both inputs must give the same real output) as controls.  Run with the engine copy before the fix
(real input took the real-only grouped steps) and after it."""
import sys, os
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_inf'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps
from test_umps import ladder
from yc_uniform import sym_dims


def compare(ex, p, label, seed=0):
    ex.residuals = []                                                  # set by lowest() normally (linear-solve residual log)
    rng = np.random.default_rng(seed); x = ex.project(cp.asarray(rng.standard_normal(ex.n)))
    yr = ex.apply(x, p); yc = ex.apply(x.astype(cp.complex128), p); sc = float(cp.abs(yc).max())
    dre = float(cp.abs(cp.real(yr) - cp.real(yc)).max())/sc; dim = float(cp.abs(cp.imag(yr) - cp.imag(yc)).max())/sc; imc = float(cp.abs(cp.imag(yc)).max())/sc
    u = ex.project(cp.asarray(rng.standard_normal(ex.n) + 1j*rng.standard_normal(ex.n))); v = ex.project(cp.asarray(rng.standard_normal(ex.n) + 1j*rng.standard_normal(ex.n)))
    Au, Av = ex.apply(u, p), ex.apply(v, p); h = abs(complex(cp.vdot(u, Av) - cp.vdot(Au, v)))/(float(cp.linalg.norm(u))*float(cp.linalg.norm(Av)))
    print(f'{label}, sigma = {ex.sigma}, p = {p/np.pi:.2f} pi: real-input output dtype {yr.dtype}; |Re(y_real - y_complex)| {dre:.1e}, |Im(y_real - y_complex)| {dim:.1e} '
          f'(relative to max |y_complex|); |Im y_complex| {imc:.1e}; Hermiticity |<u,Av> - <Au,v>| / (|u||Av|) {h:.1e}', flush=True)
    return dre, dim


worst_complex = []
# ladder at J_leg = 0.3
Lx = 24; m = ed.Model(ladder(Lx, 1.0, 0.3)); E, eng, info = ed.ground_state(m, 16, nup=Lx, K=0, seed=0)
dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
cell = umps.Cell(ed, m, [2, 3]); u = umps.Uniform.random(cell, dims, seed=1); u.vumps(tol=1e-11, maxit=400)
g = ug.UniformGPU(ug.Geometry(m, 2, r0=2), u.dims).from_host(u); g.environments(tol=1e-13); ex = xg.ExcitationGPU(g, (1, 1))
for p in (0.0, 0.4*np.pi, np.pi):
    r = compare(ex, p, 'ladder J_leg = 0.3')
    if abs(np.sin(p)) > 1e-14:
        worst_complex.append(max(r))
# kagome YC4
lat = ed.kagome_cylinder(9, 2); m9 = ed.Model(lat); E, eng, info = ed.ground_state(m9, 16, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, 8+a), 2) for a in range(4)]
m5 = ed.Model(ed.kagome_cylinder(5, 2)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform.random(cell, dims, seed=3); u.vumps(tol=1e-9, maxit=400)
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), u.dims).from_host(u); g.environments(tol=1e-13)
for sig, ps in (((1, 1), (0.0, 0.5*np.pi)), ((1, 0), (0.4*np.pi, np.pi)), ((0, 0), (0.4*np.pi,))):
    ex = xg.ExcitationGPU(g, sig)
    for p in ps:
        r = compare(ex, p, 'YC4')
        if abs(np.sin(p)) > 1e-14:
            worst_complex.append(max(r))
print(f'apply_check: largest real/complex-input difference at complex momenta {max(worst_complex):.1e}', flush=True)
