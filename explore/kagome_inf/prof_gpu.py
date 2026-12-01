#!/usr/bin/env python3
"""Where the time goes in edc_umps_gpu / edc_uexc_gpu on one H100, for a saved infinite YC state (yc_uniform_gpu.py save=).

    prof_gpu.py ENGINE_DIR state.pkl [K=1] [p/pi=0] [reps=3]

Background: environments (both GMRES solves and passes), one H_AC product, one H_C product, the gauge step.
Excitation: setup; one application split into left B-environments, right B-environments, local terms, projections.
Every interval ends with a device synchronisation."""
import sys, os, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

kw = dict(a.split('=') for a in sys.argv[3:]); K = int(kw.get('K', 1)); p = float(kw.get('p', 0.0))*np.pi; reps = int(kw.get('reps', 3)); nv = int(kw.get('vumps', 0))
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(geo, st['dims']).from_host(u)


def timed(f, n=reps):
    cp.cuda.Device().synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        r = f()
    cp.cuda.Device().synchronize(); return (time.perf_counter()-t0)/n, r


print(f'YC{2*c}, bond dimensions {[int(b.dims.sum()) for b in g.bond[:4]]}, sectors {[int((b.dims > 0).sum()) for b in g.bond[:4]]}, layer sizes {[pp.size for pp in g.P]}', flush=True)
def cold_env():
    g._lx0 = g._rx0 = None; return g.environments(tol=1e-12)
g.environments(tol=1e-12); t, e = timed(cold_env, 2); print(f'environments from cold starts: {t:.3f} s (left residual {g.env_info["residual_left"]:.1e}, right {g.env_info["residual_right"]:.1e}); energy per spin {e/24 if c == 4 else e/(6*c):.9f}', flush=True)
g.batched = False; t0_, e0_ = timed(cold_env, 2); g.batched = True
g.grouped_growth = False; tg_, eg_ = timed(cold_env, 2); g.grouped_growth = True
print(f'   with the engine growth functions (PlanDev per call, label loops): {tg_:.3f} s, energy difference {abs(e-eg_):.1e}', flush=True)
print(f'   the same with the per-label loops: {t0_:.3f} s, energy difference {abs(e-e0_):.1e} (transfer steps: {type(g.BTL[0]).__name__})', flush=True)
for l in range(4):
    X = cp.random.standard_normal(int(g.P[l].LHoff[-1])); ta, ya = timed(lambda: g.BTL[l].apply(X), 20); tb, yb = timed(lambda: g._tl(l, g.AL[l], X), 20)
    print(f'   one left transfer step, layer {l}: grouped {ta*1e3:.2f} ms, label loops {tb*1e3:.2f} ms, difference {float(cp.abs(ya-yb).max()):.1e}', flush=True)
for b in range(4):
    x = g.C[b]; t1, y1 = timed(lambda: g.hc_direct(b, x), 5); t2, y2 = timed(lambda: g._hc_grouped(b)(x), 5)
    print(f'   bond {b}: H_C direct form {t1*1e3:.2f} ms (label and term loops), grouped {t2*1e3:.2f} ms, difference {float(cp.abs(y1-y2).max()):.1e}', flush=True)
import edc_dmrg_gpu as eg
for l in range(4):
    H = g.product(l); t1, y1 = timed(lambda: H.apply(g.AC[l])); t2, _ = timed(lambda: g.hc_apply(l, H, g.C[(l+1) % 4]))
    H0 = eg.Product(ug._Adapter(g, l), geo.r0+l, {}); H0._t = lambda k, t: t; t0_, y0 = timed(lambda: H0.apply(g.AC[l])); d = float(cp.abs(y1-y0).max()); del H0
    print(f'   layer {l}: H_AC product {t1*1e3:.1f} ms (grouped cuBLAS, one slab block) against {t0_*1e3:.1f} ms (edc_dmrg_gpu.Product, label loops), difference {d:.1e}; '
          f'H_C product {t2*1e3:.1f} ms ({g.P[l].size} numbers)', flush=True)
g.gauge(); t, _ = timed(lambda: g.gauge(), 2); print(f'gauge (polar decompositions): {t:.3f} s; measured per layer (gram, host, device): ' + ', '.join(f'{v["gram"]:.3f}/{v[True]:.3f}/{v[False]:.3f}' for v in getattr(g, 'gauge_times', {}).values()), flush=True)
for l in range(4):
    a1 = g._gauge_layer(l, False); a2 = g._gauge_layer_gram(l)
    print(f'   layer {l}: Gram route against device SVD: A_L {float(cp.abs(a1[0]-a2[0]).max()):.1e}, A_R {float(cp.abs(a1[1]-a2[1]).max()):.1e}; errors {a1[2]:.1e}/{a2[2]:.1e}, {a1[3]:.1e}/{a2[3]:.1e}', flush=True)
t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, (1, K)); cp.cuda.Device().synchronize(); print(f'excitation setup K = {K}: {time.perf_counter()-t0:.2f} s, {ex.n} numbers', flush=True)
rng = np.random.default_rng(0); x = ex.project(cp.asarray(rng.standard_normal(ex.n) + (1j*rng.standard_normal(ex.n) if abs(np.sin(p)) > 1e-12 else 0)))
B = ex.split(x); UB = [xg.m2u(ex.TX[l], B[l]) for l in range(4)]; ex.residuals = []; ex.steps.load_vector(B, UB)
t1, _ = timed(lambda: ex._left_envs(B, UB, p, 1e-12)); t2, _ = timed(lambda: ex._right_envs(B, UB, p, 1e-12)); t3, _ = timed(lambda: ex.apply(x, p, 1e-12)); t4, _ = timed(lambda: ex.project(x))
print(f'one application {t3:.3f} s: left B-environments {t1:.3f} s, right {t2:.3f} s, projection {t4*1e3:.1f} ms, rest (local terms) {t3-t1-t2-2*t4:.3f} s; linear residuals {max(ex.residuals):.1e}', flush=True)
ya = ex.apply(x, p, 1e-12); ex.loops = True; t5, yb = timed(lambda: ex.apply(x, p, 1e-12)); ex.loops = False
print(f'   the same application with the label loops: {t5:.3f} s; grouped against loops {float(cp.abs(ya-yb).max()):.1e} (largest entry {float(cp.abs(yb).max()):.1e})', flush=True)
Z = cp.random.standard_normal(int(ex.oLB[0][-1])); lt, _ = timed(lambda: ex._left_step(0, Z, None, transfer_only=True), 20); gt, _ = timed(lambda: ex.BL[0].apply(Z), 20)
print(f'   one mixed transfer step (layer 0): label loops {lt*1e3:.2f} ms, grouped {gt*1e3:.2f} ms', flush=True)
print(f'device memory pool {cp.get_default_memory_pool().total_bytes()/2**30:.2f} GB', flush=True)
if nv:                                                                    # whole VUMPS iterations from the saved state, with the routes chosen by timing
    g.environments(tol=1e-12); cp.cuda.Device().synchronize(); t0 = time.perf_counter(); g.vumps(tol=1e-14, maxit=nv); cp.cuda.Device().synchronize(); tv = time.perf_counter()-t0
    print(f'{nv} VUMPS iterations: {tv:.1f} s, {tv/nv:.2f} s per iteration (first includes route timing); last error {g.history[-1]["error"]:.1e}; H_C routes {getattr(g, "hc_times", {})}', flush=True)
