#!/usr/bin/env python3
"""Infinite YC(2c) under spin flux theta (uniform gauge, edc_twist): the saved theta = 0 state continued
in steps of theta by VUMPS at fixed sector sizes, then one-layer Delta S^z = 1 levels at the last theta and at theta = 0.

    twist_inf.py ENGINE_DIR state.pkl OUT.json thetas=0.25,0.5,0.75,1 [cases=K:p,...] [tol=1e-8] [maxit=1500] [save=DIR]
                 [residuals=estimate|true] [etol=] [ecap=] [lean=0|1] [krylov=40] [every=N]

thetas in units of pi; every step starts from the converged state of the step before (the theta = 0 state first).
Per step: energy per spin of the starting state under the new Hamiltonian, energy per spin after VUMPS, iterations,
gauge error, the entanglement entropy of the four bonds (from C), seconds, and the VUMPS stop rule.  Levels: S^z = +1,
K and p (per two-ring cell) from `cases` (default K = 0..c-1 at p = 0, pi), two levels.

residuals: 'estimate' (default) records beta_m |s_m| of each level's Ritz pair, which costs no product, and writes
`residual_true: null`; 'true' also replays the run to measure |H x - E x| of both levels (one more pass over the whole
run: 310 of 623 products in a test run).  Use 'true' only for the points that are read as physics — the lowest branch,
near degeneracies, layer weights, anything entering a table — and 'estimate' for scan points whose only job is finding
the branch.  Both numbers are always written (see edc_uexc_gpu.level_record); `residual_mode` says which was measured.
etol, ecap: the VUMPS energy stop rule (off unless given; see edc_umps_gpu.UniformGPU.vumps).  Without them a large-D
state can run into maxit with the gauge error still above tol (a test run, stop = iterations).
peak_pool_gb is the CuPy pool's total_bytes after the levels are done (a reserved figure, not the nvidia-smi peak)."""
import sys, os, time, json, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_twist as tw
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

st0 = pickle.load(open(sys.argv[2], 'rb')); c = st0['c']; outp = sys.argv[3]; kw = dict(a.split('=', 1) for a in sys.argv[4:])
if 2*c > 10:                                                       # rings of more than 10 spins (YC12: 12): dense layer basis up to 12 spins (big_layers)
    sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus')); import big_layers; big_layers.enable(ed, 12)
thetas = [float(x) for x in kw.get('thetas', '1').split(',')]; tol = float(kw.get('tol', 1e-8)); maxit = int(kw.get('maxit', 1500)); save = kw.get('save')
rmode = kw.get('residuals', 'estimate'); assert rmode in ('estimate', 'true'), "residuals must be estimate or true"
etol = float(kw['etol']) if kw.get('etol') else None; ecap = float(kw['ecap']) if kw.get('ecap') else 1e-6   # 1e-6: the vumps default
lean = kw.get('lean', '0') == '1'; krylov = int(kw.get('krylov', 40)); every = int(kw.get('every', 0))   # lean=1: no batched buffers (YC12 D = 800 ran out of memory with them); krylov: Lanczos vectors per layer; every=N: a VUMPS line per N iterations
vlog = (lambda msg: print(msg, flush=True) if int(msg.split(':')[0].split()[-1]) % every == 0 else None) if every else None
cases = [tuple(float(v) for v in s.split(':')) for s in kw['cases'].split(',')] if kw.get('cases') else [(K, p) for p in (0.0, 1.0) for K in range(c)]
nsp = 6*c; res = dict(state=sys.argv[2], c=c, residuals=rmode, etol=etol, err_cap=ecap, steps=[], levels={})


def entropy(u):
    out = []
    for l in range(4):
        s = np.concatenate([np.linalg.svd(Cm, compute_uv=False) for Cm in u.C[l].values() if Cm.size]); p = s**2/np.sum(s**2); p = p[p > 1e-300]
        out.append(float(-np.sum(p*np.log(p))))
    return out


def levels(theta, u, dims):
    m5 = tw.TwistModel(ed.kagome_cylinder(5, c), theta*np.pi) if theta else ed.Model(ed.kagome_cylinder(5, c))
    g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), dims, batched=not lean).from_host(u); g.environments(tol=1e-12); rows = []
    for K, pn in cases:
        cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, (1, int(K)))
        w, _, info = ex.lowest(pn*np.pi, k=2, tol=1e-7, maxit=900, residuals=rmode, level_tol=1e-12)
        r = dict(K=int(K), p_over_pi=pn, levels=sorted(float(x) for x in w), **xg.level_record(info), overlaps=info.get('overlaps', {}), seconds=time.perf_counter()-t0,
                 products=info['applications'], products_solve=info.get('products_solve'), products_replay=info.get('products_replay'),
                 seconds_solve=info.get('seconds_solve'), seconds_residuals=info.get('seconds_residuals'), peak_pool_gb=info['peak_gb']); rows.append(r)
        rs = r['residual_true'] if r['residual_true'] is not None else r['residual_estimate']
        print(f'   theta = {theta:.2f} pi, S_z = +1, K = {int(K)}, p = {pn:.2f} pi: ' + ', '.join(f'{x:.8f}' for x in r['levels']) + f'   ({r["residual_mode"]} residuals ' + ', '.join(f'{x:.0e}' for x in rs)
              + ''.join(f', |<x{k.replace("-", "|x")}>| = {v:.1e}' for k, v in r['overlaps'].items()) + f', {r["products"]} products ({r["products_solve"]}+{r["products_replay"]}), {r["seconds"]:.0f} s)', flush=True)
        del ex
    del g; cp.get_default_memory_pool().free_all_blocks()
    return rows


cell0 = umps.Cell(ed, ed.Model(ed.kagome_cylinder(5, c)), [4, 5, 6, 7]); u = umps.Uniform(cell0, st0['dims']); u.AC, u.AL, u.AR, u.C = st0['AC'], st0['AL'], st0['AR'], st0['C']
dims = st0['dims']; print(f'YC{2*c} state {sys.argv[2]}: bond dimensions {[int(sum(d.values())) for d in dims]}, energy per spin {st0["e"]/nsp:.9f}; entropies {[round(x, 4) for x in entropy(u)]}', flush=True)
if kw.get('skip0', '0') != '1':                                       # skip0=1: no theta = 0 levels (already measured)
    res['levels']['0'] = levels(0.0, u, dims); json.dump(res, open(outp, 'w'), indent=1)
for th in thetas:
    t0 = time.perf_counter(); m5 = tw.TwistModel(ed.kagome_cylinder(5, c), th*np.pi); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); geo = ug.Geometry(m5, 4, r0=4)
    g = ug.UniformGPU(geo, dims, batched=not lean).from_host(u); g.environments(tol=1e-12); e_start = g.e/nsp
    g.vumps(tol=tol, maxit=maxit, etol=etol, err_cap=ecap, krylov=krylov, log=vlog); u = g.to_host(cell); S = entropy(u)
    row = dict(theta_over_pi=th, E_per_spin_start=e_start, E_per_spin=g.e/nsp, iterations=len(g.history), error=g.history[-1]['error'], stop=getattr(g, 'stop', None), etol=etol, err_cap=ecap, entropies=S, seconds=time.perf_counter()-t0, peak_device_gb=g.peak_gb)
    res['steps'].append(row); json.dump(res, open(outp, 'w'), indent=1)
    print(f'theta = {th:.2f} pi: start {e_start:.9f}, VUMPS {g.e/nsp:.9f} per spin ({len(g.history)} iterations, error {g.history[-1]["error"]:.1e}, stop {row["stop"]}), entropies {[round(x, 4) for x in S]}, {row["seconds"]:.0f} s', flush=True)
    g.release(); del g
    if save:
        os.makedirs(save, exist_ok=True); pickle.dump(dict(dims=dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, e=row['E_per_spin']*nsp, c=c, theta_over_pi=th), open(os.path.join(save, f'yc{2*c}_theta{th:.2f}.pkl'), 'wb'))
res['levels'][f'{thetas[-1]}'] = levels(thetas[-1], u, dims); json.dump(res, open(outp, 'w'), indent=1)
print('twist_inf: done', flush=True)
