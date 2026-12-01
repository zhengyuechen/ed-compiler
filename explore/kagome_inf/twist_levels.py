#!/usr/bin/env python3
"""One-layer Delta S^z = 1 levels on saved spin-flux states (twist_inf.py save=), every K at p = 0, pi.

    twist_levels.py ENGINE_DIR OUT.json state1.pkl [state2.pkl ...] [residuals=estimate|true]

The flux of each state is read from the file (theta_over_pi).  Two levels per case.  residuals='estimate' (default)
records beta_m |s_m| per level for free and writes `residual_true: null`; 'true' also replays the run to measure
|H x - E x| (one extra pass over the whole run).  Both numbers and `residual_mode` are always written; see
edc_uexc_gpu.level_record."""
import sys, os, time, json, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_twist as tw
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

outp = sys.argv[2]; kw = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a); paths = [a for a in sys.argv[3:] if '=' not in a]
rmode = kw.get('residuals', 'estimate'); assert rmode in ('estimate', 'true'), "residuals must be estimate or true"
res = dict(residuals=rmode, states=[])
for path in paths:
    st = pickle.load(open(path, 'rb')); c = st['c']; th = st['theta_over_pi']
    m5 = tw.TwistModel(ed.kagome_cylinder(5, c), th*np.pi); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims']).from_host(u); g.environments(tol=1e-12); row = dict(state=path, theta_over_pi=th, E_per_spin=g.e/(6*c), levels=[])
    print(f'{path}: theta = {th:.2f} pi, energy per spin {g.e/(6*c):.9f}', flush=True)
    for pn in (0.0, 1.0):
        for K in range(c):
            cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, (1, K))
            w, _, info = ex.lowest(pn*np.pi, k=2, tol=1e-7, maxit=900, residuals=rmode, level_tol=1e-12)
            r = dict(K=K, p_over_pi=pn, levels=sorted(float(x) for x in w), **xg.level_record(info), seconds=time.perf_counter()-t0,
                 products=info['applications'], products_solve=info.get('products_solve'), products_replay=info.get('products_replay')); row['levels'].append(r)
            rs = r['residual_true'] if r['residual_true'] is not None else r['residual_estimate']
            print(f'   K = {K}, p = {pn:.0f} pi: ' + ', '.join(f'{x:.8f}' for x in r['levels']) + f'   ({r["residual_mode"]} residuals ' + ', '.join(f'{x:.0e}' for x in rs) + f', {r["seconds"]:.0f} s)', flush=True)
            del ex
    del g; cp.get_default_memory_pool().free_all_blocks(); res['states'].append(row); json.dump(res, open(outp, 'w'), indent=1)
print('twist_levels: done', flush=True)
