#!/usr/bin/env python3
"""Background for the two-card feasibility test: grow a saved YC state to a larger D with the spectrum
rule and measure whether one-card VUMPS at that D fits, as bytes IN USE (not the pool's reserved total).

    grow_probe.py ENGINE_DIR state.pkl OUT_DIR D_new [maxit=5] [tol=1e-8] [etol=1e-10] [ecap=1e-5] [continue=1: state already at D_new, VUMPS only]

Writes OUT_DIR/yc8_D{D_new}_spectrum_grown_UNCONVERGED_feasibility.pkl right after the enlargement (no iterations),
then runs at most `maxit` VUMPS iterations with an in-use peak hook; if they fit, the state after them is saved too
(..._after{n}it_UNCONVERGED_feasibility.pkl).  The previous stage is released before the new one goes on the card
(yc_uniform_gpu keeps it).  Every file and the JSON carry the label below: these are not physics results."""
import sys, os, json, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap')); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import umps
from yc_uniform_gpu import spectrum_dims

LABEL = 'unconverged background, two-card feasibility test, not a physics result'
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; out = sys.argv[3]; Dn = int(sys.argv[4]); kw = dict(a.split('=', 1) for a in sys.argv[5:])
maxit = int(kw.get('maxit', 5)); tol = float(kw.get('tol', 1e-8)); etol = float(kw.get('etol', 1e-10)); ecap = float(kw.get('ecap', 1e-5))
os.makedirs(out, exist_ok=True); pool = cp.get_default_memory_pool()


class Peak(cp.cuda.MemoryHook):
    name = 'grow_peak'

    def __init__(self):
        self.peak = pool.used_bytes()

    def malloc_postprocess(self, **k):
        self.peak = max(self.peak, pool.used_bytes())


m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
u0 = umps.Uniform(cell, st['dims']); u0.AC, u0.AL, u0.AR, u0.C = st['AC'], st['AL'], st['AR'], st['C']
rec = dict(label=LABEL, source=sys.argv[2], D_new=Dn, maxit=maxit, device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
hk = Peak(); hk.__enter__(); t0 = time.perf_counter()
cont = kw.get('continue', '0') == '1'                            # continue=1: the loaded state is already at D_new; VUMPS only
it0 = int(st.get('iterations', 0)) if cont else 0
if cont:                                                         # no device copy of the source first: at D ~ 1900 it fragmented the pool and the
    u = u0; rec['continued_from_iterations'] = it0               # first VUMPS iteration then failed a 13.9 GB allocation with 57.5 GiB in use
else:
    g = ug.UniformGPU(geo, st['dims']).from_host(u0); g.environments(tol=1e-12); rec['E_per_spin_source'] = g.e/nsp
    dims = spectrum_dims(g, Dn, c); u = g.to_host(cell); g.release(); del g; pool.free_all_blocks()
rec['source_stage_in_use_peak_GiB'] = hk.peak/2**30; hk.peak = pool.used_bytes()
if not cont:
    t1 = time.perf_counter(); u.grow(dims); rec['seconds_enlargement'] = time.perf_counter()-t1
rec['bond_dimensions'] = [int(sum(v for v in d.values())) for d in u.dims]
if not cont:
    f0 = os.path.join(out, f'yc{2*c}_D{Dn}_spectrum_grown_UNCONVERGED_feasibility.pkl')
    pickle.dump(dict(dims=u.dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, c=c, label=LABEL, iterations=0, source=sys.argv[2]), open(f0, 'wb')); rec['saved_grown'] = f0
print(json.dumps(rec), flush=True)
try:
    h = ug.UniformGPU(geo, u.dims).from_host(u); rec['in_use_after_upload_GiB'] = pool.used_bytes()/2**30
    h.vumps(tol=tol, maxit=maxit, etol=etol, err_cap=ecap); hk.__exit__(None, None, None)
    rec.update(fits=True, vumps_in_use_peak_GiB=hk.peak/2**30, vumps_pool_total_GiB=pool.total_bytes()/2**30, iterations=len(h.history),
               seconds_per_iteration=[x['seconds'] for x in h.history], errors=[x['error'] for x in h.history], E_per_spin=h.e/nsp)
    n_it = it0+len(h.history); rec.update(total_iterations=n_it, stop=getattr(h, 'stop', None), final_error=h.history[-1]['error'])
    u2 = h.to_host(cell); f1 = os.path.join(out, f'yc{2*c}_D{Dn}_after{n_it}it_UNCONVERGED_feasibility.pkl')
    pickle.dump(dict(dims=h.dims, AC=u2.AC, AL=u2.AL, AR=u2.AR, C=u2.C, c=c, label=LABEL, iterations=n_it, source=sys.argv[2], e=h.e), open(f1, 'wb')); rec['saved_after_iterations'] = f1
except cp.cuda.memory.OutOfMemoryError as e:
    hk.__exit__(None, None, None)
    rec.update(fits=False, error=str(e)[:300], in_use_peak_before_failure_GiB=hk.peak/2**30, pool_total_GiB=pool.total_bytes()/2**30)
rec['seconds'] = time.perf_counter()-t0
json.dump(rec, open(os.path.join(out, f'grow_probe_D{Dn}' + (f'_continue{it0}' if cont else '') + '.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in rec.items() if k not in ('seconds_per_iteration', 'errors')}, default=float), flush=True)
print('done', flush=True)
