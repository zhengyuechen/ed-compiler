#!/usr/bin/env python3
"""S_z = 0 excitations with momentum K around the cylinder on a saved infinite YC state (edc_uexc_gpu with
sigma = (0, K); for K = 0 the trivial sector, with the fixed point of the transfer matrices projected out of the
environment solves, as MPSKit does).  Their total spin is 0 or >= 1; the S = 1 members appear also with S_z = +1
at the same (K, p), so levels below the S_z = +1 levels are singlets.

    singlet_exc.py ENGINE_DIR state.pkl out.json K:p/pi,... [nev=3]"""
import sys, os, json, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; out = sys.argv[3]; cases = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in sys.argv[4].split(',')]
kw = dict(a.split('=') for a in sys.argv[5:]); nev = int(kw.get('nev', 3))
m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(geo, st['dims']).from_host(u); e = g.environments(tol=1e-12); res = dict(state=sys.argv[2], E_per_spin=e/nsp, bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], levels=[])
print(f'{sys.argv[2]}: energy per spin {e/nsp:.9f}, bond dimensions {res["bond_dimensions"]}', flush=True)
for K, pn in cases:
    ex = xg.ExcitationGPU(g, (0, K)); w, _, info = ex.lowest(pn*np.pi, k=nev, tol=1e-7)
    res['levels'].append(dict(Sz=0, K=K, p_over_pi=pn, levels=[float(x) for x in w], seconds=info['seconds'], applications=info['applications'], numbers=ex.n)); json.dump(res, open(out, 'w'), indent=1)
    print(f'  S_z = 0, K = {K}, p = {pn:.2f} pi: ' + ', '.join(f'{x:.6f}' for x in w) + f'   ({ex.n} numbers, {info["seconds"]:.0f} s, {info["applications"]} applications)', flush=True)
