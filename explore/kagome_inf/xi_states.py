#!/usr/bin/env python3
"""Correlation lengths of saved infinite YC states per charge sector: the leading eigenvalues of the
one-cell transfer matrix in the sectors (dS_z, K), from edc_uexc_gpu.transfer_spectrum.  xi in unit cells (two
rings); in the trivial sector the second eigenvalue.  For finite-correlation-length scaling of the gaps.

    xi_states.py ENGINE_DIR out.json state1.pkl [state2.pkl ...] [sectors=0:0,1:0,1:1,1:2,0:1,0:2]"""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

out = sys.argv[2]; files = [a for a in sys.argv[3:] if '=' not in a]; kw = dict(a.split('=') for a in sys.argv[3:] if '=' in a)
sectors = [tuple(int(x) for x in s.split(':')) for s in kw.get('sectors', '0:0,1:0,1:1,1:2,0:1,0:2').split(',')]; res = []; lean = kw.get('lean', '0') == '1'   # lean=1: no batched buffers
for f in files:
    st = pickle.load(open(f, 'rb')); c = st['c']
    if 2*c > 10:
        sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus')); import big_layers; big_layers.enable(ed, 12)
    m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
    u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    g = ug.UniformGPU(geo, st['dims'], batched=not lean).from_host(u); e = g.environments(tol=1e-12); rec = dict(state=os.path.basename(f), bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], E_per_spin=e/nsp, sectors={})
    for sg in sectors:
        t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, sg); ev, acc = xg.transfer_spectrum(ex, k=4); a = np.abs(ev)
        lead = a[1] if sg == (0, 0) else a[0]; xi = -1.0/np.log(lead) if 0 < lead < 1 else float('inf')
        rec['sectors'][f'{sg[0]}:{sg[1]}'] = dict(moduli=a.tolist(), phases_over_pi=(np.angle(ev)/np.pi).tolist(), xi_cells=float(xi), accuracy=acc, seconds=time.perf_counter()-t0)
        print(f'{rec["state"]} (D = {max(rec["bond_dimensions"])}): sector {sg}: |lambda| ' + ', '.join(f'{x:.6f}' for x in a) + f';  xi = {xi:.4f} cells  (passes agree to {acc:.0e}, {time.perf_counter()-t0:.0f} s)', flush=True)
        del ex
    res.append(rec); json.dump(res, open(out, 'w'), indent=1)
