#!/usr/bin/env python3
"""edc.umps.excitations (plane-wave excitations on the GPU) against the numpy reference explore/kagome_inf/uexc.py.  Needs a GPU.

    test_uexc_gpu.py

1. Decoupled rungs: the excitation costs J_perp = 1 at three momenta.
2. Ladder, J_leg = 0.3, sector sizes of the finite engine at D = 16: the two lowest levels at cell momenta 0, 0.4 pi
   (complex arithmetic) and pi agree with the numpy implementation (1e-8) and with exact diagonalisation of the periodic
   ladder of 12 rungs from the compiler's ED engine (bench/ladder_bench_J03.json; 5e-5, its own size drift).
3. Kagome YC4, sector sizes of D = 16 (9 rings): S_z = +1, K = 0 and 1, p = 0, pi, 0.5 pi against the numpy
   implementation on the same background (1e-7).
Timing: one application of the effective Hamiltonian on both."""
import sys, os, time, json
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(here, 'src')); sys.path.insert(0, os.path.join(here, 'explore', 'kagome_inf'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import umps, uexc
from test_umps import ladder
from yc_uniform import sym_dims


def check(model, layers, u, cases, label, tol):
    geo = ug.Geometry(model, len(layers), r0=layers[0]); g = ug.UniformGPU(geo, u.dims).from_host(u); g.environments(tol=1e-13); worst = 0.0
    for sigma, p in cases:
        t0 = time.perf_counter(); exn = uexc.Excitation(u, sigma); wn, _ = exn.lowest(p, k=2, tol=1e-10); tn = time.perf_counter()-t0
        t0 = time.perf_counter(); exg = xg.ExcitationGPU(g, sigma); ts = time.perf_counter()-t0; wg, _, info = exg.lowest(p, k=2, tol=1e-10); tg = time.perf_counter()-t0
        rng = np.random.default_rng(1); x = exg.project(cp.asarray(rng.standard_normal(exg.n))); t1 = time.perf_counter(); exg.apply(x, p); cp.cuda.Device().synchronize(); ta = time.perf_counter()-t1
        rng2 = cp.random.default_rng(2); bw = 0.0                     # batched transfer steps against the per-label loops
        for l in range(exg.L):
            X = rng2.standard_normal(int(exg.oLB[l][-1]) or 1); a = exg.BL[l].apply(X); b_ = exg._left_step(l, X, None, transfer_only=True)[0]; bw = max(bw, float(cp.abs(a-b_).max())/max(1e-300, float(cp.abs(b_).max())))
            Y = rng2.standard_normal(int(exg.oR1[(l+1) % exg.L][-1]) or 1); a = exg.BR[l].apply(Y); b_ = exg._right_step(l, Y, overlap_only=True)[0]; bw = max(bw, float(cp.abs(a-b_).max())/max(1e-300, float(cp.abs(b_).max())))
        assert bw < 1e-13, bw
        d = float(np.abs(np.sort(wn)-np.sort(wg)).max()); worst = max(worst, d)
        print(f'{label}, sigma = {sigma}, p = {p/np.pi:.2f} pi: numpy {wn[0]:.10f}, {wn[1]:.10f} ({exn.n} parameters, {tn:.1f} s);  GPU {wg[0]:.10f}, {wg[1]:.10f} ({exg.n} numbers, '
              f'{tg:.1f} s of which setup {ts:.1f} s, {info["applications"]} applications, one application {ta*1e3:.0f} ms, worst linear residual {info["worst_linear_residual"]:.1e}; batched steps against loops {bw:.0e});  difference {d:.1e}', flush=True)
    assert worst < tol, worst
    return g


# ---- 1. decoupled rungs
m = ed.Model(ladder(6, 1.0, 0.0)); cell = umps.Cell(ed, m, [2, 3]); u = umps.Uniform.random(cell, [{(0, 0): 1}, {(0, 1): 1}]); u.vumps(tol=1e-12, maxit=20)
geo = ug.Geometry(m, 2, r0=2); g = ug.UniformGPU(geo, u.dims).from_host(u); g.environments(tol=1e-13)
for p in (0.0, 0.7, np.pi):
    w, _, info = xg.ExcitationGPU(g, (1, 1)).lowest(p, k=2, tol=1e-12); assert np.abs(w-1.0).max() < 1e-10, (p, w)
print('decoupled rungs: the excitation costs J_perp = 1 at three momenta (GPU)', flush=True)

# ---- 2. ladder at J_leg = 0.3
Lx = 24; m = ed.Model(ladder(Lx, 1.0, 0.3)); E, eng, info = ed.ground_state(m, 16, nup=Lx, K=0, seed=0)
dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
cell = umps.Cell(ed, m, [2, 3]); u = umps.Uniform.random(cell, dims, seed=1); u.vumps(tol=1e-11, maxit=400); u.environments(tol=1e-13)
check(m, [2, 3], u, [((1, 1), 0.0), ((1, 1), 0.4*np.pi), ((1, 1), np.pi)], 'ladder J_leg = 0.3', 1e-8)
bench = json.load(open(os.path.join(here, 'explore', 'kagome_inf', 'bench', 'ladder_bench_J03.json')))['sizes']['12']
ref = {round(r['k_over_pi'], 4): r['gap'][0] for r in bench['levels'] if r['parity'] == -1}
g2 = ug.UniformGPU(ug.Geometry(m, 2, r0=2), u.dims).from_host(u); g2.environments(tol=1e-13); ex = xg.ExcitationGPU(g2, (1, 1))
w, _, _ = ex.lowest(0.0, k=2, tol=1e-10); d = abs(w[0]-ref[1.0]); print(f'ladder J_leg = 0.3, p = 0: {w[0]:.8f} against the periodic ladder of 12 rungs at k = pi {ref[1.0]:.8f}, difference {d:.1e}'); assert d < 5e-5

# ---- 2b. transfer-matrix spectrum per charge sector against a dense numpy matrix of the same map (ladder, J_leg = 0.3)
from umps import tm_left
for sig in ((0, 0), (1, 1), (1, 0)):
    exn = uexc.Excitation(u, sig); keys = sorted(k for k in exn.ARs[0] if False) ; n0 = None
    lab = [(i, d) for i, d in sorted(exn.psi.dims[0].items()) if d and exn.dims_s[0].get(i, 0)]                 # bond 0 blocks: bra label i, ket label i (shifted world)
    shapes = [(i, u.dims[0][i] if i in u.dims[0] else 0, exn.dims_s[0][i]) for i in sorted(set(u.dims[0]) | set(exn.dims_s[0])) if u.dims[0].get(i, 0) and exn.dims_s[0].get(i, 0)]
    off = np.concatenate([[0], np.cumsum([a*b for _, a, b in shapes])]).astype(int); N = int(off[-1])

    def T_np(v):
        E = {i: v[off[t]:off[t+1]].reshape(a, b) for t, (i, a, b) in enumerate(shapes)}
        for l in range(2):
            E = tm_left(E, (0, 0), u.AL[l], exn.ARs[l], None, u.mod)
        return np.concatenate([E.get(i, np.zeros((a, b))).ravel() for i, a, b in shapes])
    M = np.array([T_np(e) for e in np.eye(N)]).T; ev_np = np.sort(np.abs(np.linalg.eigvals(M)))[::-1][:3]
    g3 = ug.UniformGPU(ug.Geometry(m, 2, r0=2), u.dims).from_host(u); g3.environments(tol=1e-13); ev_g, acc = xg.transfer_spectrum(xg.ExcitationGPU(g3, sig), k=3)
    d = float(np.abs(np.sort(np.abs(ev_g))[::-1][:3] - ev_np).max())
    print(f'transfer matrix, sector {sig}: |lambda| GPU {np.round(np.abs(ev_g), 10)}, dense numpy {np.round(ev_np, 10)}, difference {d:.1e} (passes agree to {acc:.0e})', flush=True); assert d < 1e-8

# ---- 3. kagome YC4
lat = ed.kagome_cylinder(9, 2); m9 = ed.Model(lat); E, eng, info = ed.ground_state(m9, 16, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, 8+a), 2) for a in range(4)]
m5 = ed.Model(ed.kagome_cylinder(5, 2)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform.random(cell, dims, seed=3); u.vumps(tol=1e-9, maxit=400); u.environments(tol=1e-13)
print(f'YC4 background, D = 16 sectors: {u.e/12:.9f} per spin, error {u.history[-1]["error"]:.1e}', flush=True)
check(m5, [4, 5, 6, 7], u, [((1, 0), 0.0), ((1, 1), 0.0), ((1, 0), np.pi), ((1, 1), 0.5*np.pi)], 'YC4', 1e-7)
# ---- 4. trivial sector (S_z = 0, K = 0) with the fixed point projected out (YC4, D = 16 sectors)
g4 = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), u.dims).from_host(u); g4.environments(tol=1e-13)
ex = xg.ExcitationGPU(g4, (0, 0)); w_reg, _, _ = ex.lowest(0.4*np.pi, k=2, tol=1e-10); ex.regularize = False; w_raw, _, _ = ex.lowest(0.4*np.pi, k=2, tol=1e-10)
d1 = float(np.abs(w_reg - w_raw).max()); print(f'trivial sector, p = 0.4 pi: with the fixed point projected out {w_reg[0]:.10f}, {w_reg[1]:.10f}; without {w_raw[0]:.10f}, {w_raw[1]:.10f}; difference {d1:.1e}', flush=True); assert d1 < 1e-8
w_small, _, _ = ex.lowest(0.02*np.pi, k=1, tol=1e-10); ex.regularize = True; w0, _, _ = ex.lowest(0.0, k=2, tol=1e-10)
print(f'trivial sector: p = 0.02 pi without projection {w_small[0]:.8f}; p = 0 with projection {w0[0]:.8f}, {w0[1]:.8f}', flush=True); assert abs(w_small[0]-w0[0]) < 2e-3 and w0[0] > 1e-3
print('edc_uexc_gpu: tests passed')
