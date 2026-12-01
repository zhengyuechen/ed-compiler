#!/usr/bin/env python3
"""Following Delta S^z = 1 levels of infinite YC(2c) in the spin flux theta on a fine grid: crossing or
avoided crossing inside one (K, p) sector.

    twist_fine.py ENGINE_DIR state.pkl OUT.json [thetas=0.775,0.8,...] [cases=K:p,...] [k=3] [start=1] [tol=1e-8] [maxit=1500] [save=DIR]

The state (twist_inf.py save=, or a theta = 0 state) is continued by VUMPS through `thetas` (units of pi), each step
from the step before; at the start state (start=1) and after every step: energy per spin, entanglement entropies, and
for every case the k lowest levels, their residuals, the overlaps of the replayed vectors and the share of each of
the four cell layers in each level's norm (edc_uexc_gpu layer_weights: B = V_L X, <Phi|Phi> = sum_l |X_l|^2).
Two levels that cross keep their layer shares and swap order; two that repel exchange their shares smoothly.

    [residuals=estimate|true] [etol=] [ecap=]

residuals='estimate' (default) records beta_m |s_m| per level for free and writes `residual_true: null`; 'true' also
replays the run to measure |H x - E x| (one extra pass over the whole run).  Run the fine grid with 'estimate' and the
points that are read as physics — branch assignment, near degeneracies, layer weights, a table — with 'true'; the
overlaps and layer weights need the replayed vectors and so exist only in a 'true' run.  See
edc_uexc_gpu.level_record.  etol/ecap: VUMPS energy stop rule, off unless given."""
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
th0 = float(st0.get('theta_over_pi', 0.0)); thetas = [float(x) for x in kw['thetas'].split(',')] if kw.get('thetas') else []
cases = [tuple(float(v) for v in s.split(':')) for s in kw.get('cases', '0:0,3:1').split(',')]; k = int(kw.get('k', 3))
tol = float(kw.get('tol', 1e-8)); maxit = int(kw.get('maxit', 1500)); save = kw.get('save'); nsp = 6*c
rmode = kw.get('residuals', 'estimate'); assert rmode in ('estimate', 'true'), "residuals must be estimate or true"
etol = float(kw['etol']) if kw.get('etol') else None; ecap = float(kw['ecap']) if kw.get('ecap') else 1e-6   # 1e-6: the vumps default
res = dict(state=sys.argv[2], c=c, theta_start=th0, cases=[list(x) for x in cases], k=k, residuals=rmode, etol=etol, err_cap=ecap, points=[])


def model(th):
    return tw.TwistModel(ed.kagome_cylinder(5, c), th*np.pi) if th else ed.Model(ed.kagome_cylinder(5, c))


def entropy(u):
    out = []
    for l in range(4):
        s = np.concatenate([np.linalg.svd(Cm, compute_uv=False) for Cm in u.C[l].values() if Cm.size]); p = s**2/np.sum(s**2); p = p[p > 1e-300]
        out.append(float(-np.sum(p*np.log(p))))
    return out


def levels(th, u, dims, extra):
    m5 = model(th); g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), dims).from_host(u); g.environments(tol=1e-12)
    row = dict(theta_over_pi=th, E_per_spin=g.e/nsp, entropies=entropy(u), levels=[], **extra)
    print(f'theta = {th:.3f} pi: energy per spin {g.e/nsp:.9f}, entropies {[round(x, 4) for x in row["entropies"]]}', flush=True)
    for K, pn in cases:
        cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, (1, int(K)))
        w, _, info = ex.lowest(pn*np.pi, k=k, tol=1e-7, maxit=900, residuals=rmode, level_tol=1e-12)
        lw = getattr(ex, 'layer_weights', {}); r = dict(K=int(K), p_over_pi=pn, levels=[float(x) for x in w], **xg.level_record(info), overlaps=info.get('overlaps', {}),
                                                        layer_weights=[lw.get(q) for q in range(len(w))], seconds=time.perf_counter()-t0,
                                                        products=info['applications'], products_solve=info.get('products_solve'), products_replay=info.get('products_replay'),
                                                        seconds_solve=info.get('seconds_solve'), seconds_residuals=info.get('seconds_residuals'), peak_pool_gb=info.get('peak_gb'))
        row['levels'].append(r)
        rs = r['residual_true'] if r['residual_true'] is not None else r['residual_estimate']
        print(f'   K = {int(K)}, p = {pn:.0f} pi: ' + ', '.join(f'{x:.8f}' for x in r['levels']) + f'   ({r["residual_mode"]} residuals ' + ', '.join(f'{x:.0e}' for x in rs)
              + f', {r["products"]} products, {r["seconds"]:.0f} s)', flush=True)
        for q, wq in enumerate(r['layer_weights']):
            if wq:
                print(f'      level {q}: layer shares ' + ' '.join(f'{x:.4f}' for x in wq), flush=True)
        del ex
    del g; cp.get_default_memory_pool().free_all_blocks(); res['points'].append(row); json.dump(res, open(outp, 'w'), indent=1)


cell0 = umps.Cell(ed, model(th0), [4, 5, 6, 7]); u = umps.Uniform(cell0, st0['dims']); u.AC, u.AL, u.AR, u.C = st0['AC'], st0['AL'], st0['AR'], st0['C']; dims = st0['dims']
print(f'YC{2*c} state {sys.argv[2]} (theta = {th0} pi): bond dimensions {[int(sum(d.values())) for d in dims]}; cases {cases}, {k} levels each', flush=True)
if kw.get('start', '1') == '1':
    levels(th0, u, dims, dict(step=None))
for th in thetas:
    t0 = time.perf_counter(); m5 = model(th); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), dims).from_host(u); g.environments(tol=1e-12); e_start = g.e/nsp
    g.vumps(tol=tol, maxit=maxit, etol=etol, err_cap=ecap); u = g.to_host(cell)
    step = dict(E_per_spin_start=e_start, E_per_spin=g.e/nsp, iterations=len(g.history), error=g.history[-1]['error'], stop=getattr(g, 'stop', None), etol=etol, err_cap=ecap, seconds=time.perf_counter()-t0)
    print(f'theta = {th:.3f} pi: VUMPS from {e_start:.9f} to {g.e/nsp:.9f} per spin ({step["iterations"]} iterations, error {step["error"]:.1e}, stop {step["stop"]}, {step["seconds"]:.0f} s)', flush=True)
    g.release(); del g
    if save:
        os.makedirs(save, exist_ok=True); pickle.dump(dict(dims=dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, e=step['E_per_spin']*nsp, c=c, theta_over_pi=th), open(os.path.join(save, f'yc{2*c}_theta{th:.3f}.pkl'), 'wb'))
    levels(th, u, dims, dict(step=step))
print('twist_fine: done', flush=True)
