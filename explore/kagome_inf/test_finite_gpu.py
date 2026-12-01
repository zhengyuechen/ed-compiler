#!/usr/bin/env python3
"""Test of yc_uniform_gpu.finite_ground_state on the device (edc_dmrg_gpu3g) against the host engine: the finite cylinder
that fixes the first stage's sector sizes.

    test_finite_gpu.py ENGINE_DIR OUT.json c rings D [cpu=1] [E_ref=...]

Energies of both runs (equal to the sweep tolerance), the central bonds' sector sizes, the times.  cpu=0 with E_ref: the
device run only, against a recorded host energy (YC12 D0 = 100, 7 rings: -52.01776279 in 4737029)."""
import sys, os, json, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import edc_dmrg as ed
import umps
import big_layers
from yc_uniform_gpu import finite_ground_state

outp = sys.argv[2]; c, rings, D = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); kw = dict(a.split('=', 1) for a in sys.argv[6:])
if 2*c > 10:
    big_layers.enable(ed, 12)
model = ed.Model(ed.kagome_cylinder(rings, c)); mid = 4*((model.n//2)//4); res = dict(c=c, rings=rings, D=D)
for name, gpu in (('device', True),) + ((('host', False),) if kw.get('cpu', '1') == '1' else ()):
    t0 = time.perf_counter(); E, eng, info = finite_ground_state(model, D, gpu=gpu, K=0, seed=0)
    dims = [sum(umps.dims_from_finite(eng, mid+a).values()) for a in range(4)]
    res[name] = dict(E=float(E), seconds=time.perf_counter()-t0, central_bonds=dims); print(f'YC{2*c} {rings} rings D {D}, {name}: E {float(E):.10f}, central bonds {dims}, {res[name]["seconds"]:.1f} s', flush=True)
    del eng
Eref = res['host']['E'] if 'host' in res else float(kw['E_ref']); res['difference'] = abs(res['device']['E'] - Eref)
res['passed'] = res['difference'] < 1e-6*max(1.0, abs(Eref)); json.dump(res, open(outp, 'w'), indent=1)
print(f'test_finite_gpu: energy difference {res["difference"]:.1e} -> ' + ('passed' if res['passed'] else 'FAILED'), flush=True)
