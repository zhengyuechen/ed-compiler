#!/usr/bin/env python3
"""Excitation levels of a saved infinite YC state at a list of charges and momenta (thick-restart solver, one layer).

    levels.py ENGINE_DIR state.pkl OUT.json cases=Sz:K:p,... [nev=2] [tol=1e-7] [maxit=900] [residuals=estimate|true] [level_tol=1e-10]

cases: S_z : K : p/pi (p per two-ring cell).  K = 0 with S_z = 0 is the trivial sector (fixed point projected out).
Every case records levels, eigen residuals, operator products, seconds and peak device memory."""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

kw = dict(a.split('=', 1) for a in sys.argv[4:]); nev = int(kw.get('nev', 2)); tol = float(kw.get('tol', 1e-7)); maxit = int(kw.get('maxit', 900))
rmode = kw.get('residuals', 'estimate'); ltol = float(kw.get('level_tol', 1e-10))
cases = [tuple(float(x) for x in s.split(':')) for s in kw['cases'].split(',')]
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']
if 2*c > 10:                                                       # rings of more than 10 spins (YC12: 12): dense layer basis up to 12 spins (big_layers), before the model
    sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus')); import big_layers; big_layers.enable(ed, 12)
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims']).from_host(u); g.environments(tol=1e-12); del u
res = dict(state=sys.argv[2], bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], E_per_spin=g.e/nsp, cases=[]); exs = {}
print(f'YC{2*c}, bond dimensions {res["bond_dimensions"]}, energy per spin {g.e/nsp:.9f}', flush=True)
for dS, K, pn in cases:
    key = (int(dS), int(K))
    if key not in exs:
        cp.get_default_memory_pool().free_all_blocks(); exs.clear(); exs[key] = xg.ExcitationGPU(g, key)
    ex = exs[key]; w, _, info = ex.lowest(pn*np.pi, k=nev, tol=tol, maxit=maxit, residuals=rmode, level_tol=ltol); w = np.sort(w)
    r_ = [lv['residual'] for lv in sorted(info['levels'], key=lambda d: d['level'])]
    res['cases'].append(dict(Sz=key[0], K=key[1], p_over_pi=pn, levels=w.tolist(), eigen_residuals=r_, residual_mode=rmode, eigen_overlaps=info.get('overlaps', {}), applications=info['applications'], seconds=info['seconds'], peak_device_gb=info['peak_gb']))
    print(f'   S_z = {key[0]}, K = {key[1]}, p = {pn:.3f} pi: ' + ', '.join(f'{x:.6f}' for x in w) + f'   (residuals ' + ', '.join(f'{x:.0e}' for x in r_)
          + f', {info["applications"]} products, {info["seconds"]:.0f} s)', flush=True)
    json.dump(res, open(sys.argv[3], 'w'), indent=1)
print('done', flush=True)
