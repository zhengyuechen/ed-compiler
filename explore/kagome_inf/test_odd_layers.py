#!/usr/bin/env python3
"""Layers with an odd number of spins in the uniform (infinite) GPU engine.

    test_odd_layers.py ENGINE_DIR OUT.json [yc8=state.pkl]

(1) Heisenberg chain written as layers of ONE spin (every second bond has an odd offset): VUMPS energy per site against
    the Bethe value 1/4 - ln 2 = -0.4431471806 (finite-D error expected ~1e-6 at D ~ 100), bond energies on both bonds
    of the two-site cell equal (no dimerisation), and the S = 1 transfer-matrix gap closing with D.
(2) Even-layer regression: a saved YC8 state gives the same energy per spin and the same lowest S_z = +1 level at
    K = 0, p = 0 as before the change (stored: -0.438109080, 0.18249021 at D = 503).
(3) YC6 (c = 3: rings of 6, 3 spins between rings): infinite VUMPS energy per spin against the bulk energy from two
    finite cylinders of the CPU engine at the same D, (E(Lx+2) - E(Lx)) / (2 x 9 spins)."""
import sys, os, json, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, '..', 'kagome_gap')); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus'))
from fractions import Fraction
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps
from yc_uniform import sym_dims

outp = sys.argv[2]; kw = dict(a.split('=', 1) for a in sys.argv[3:]); res = {}


def chain(n):
    return ed.Lattice(1, [[Fraction(0)]]*n, [(l, 0, l+1, 0, 1.0) for l in range(n-1)], Fraction(0), f'Heisenberg chain, {n} sites')


# (1) chain
bethe = 0.25 - np.log(2); res['chain'] = []
mfin = ed.Model(chain(40)); m6 = ed.Model(chain(6)); geo = ug.Geometry(m6, 2, r0=2); cell = umps.Cell(ed, m6, [2, 3])
print('chain: cell offsets', geo.offset, 'layer label shifts', geo.lhalf, 'host', cell.lhalf, flush=True)
for D in (32, 64, 128):
    t0 = time.perf_counter(); E, eng, info = ed.ground_state(mfin, D, K=0, seed=0)
    dims = [sym_dims(umps.dims_from_finite(eng, 20+a), 1, int(mfin.lat.offset[20+a]) % 2) for a in range(2)]
    u = umps.Uniform.random(cell, dims, seed=1); g = ug.UniformGPU(geo, u.dims).from_host(u); g.vumps(tol=1e-10, maxit=3000, etol=1e-13, err_cap=1e-6)
    e = g.e/2
    ex = xg.ExcitationGPU(g, (1, 0)); ev, acc = xg.transfer_spectrum(ex, k=2); a = np.sort(np.abs(ev))[::-1]; xi = float(-2/np.log(a[0])) if 0 < a[0] < 1 else float('inf')
    row = dict(D=[int(b.dims.sum()) for b in g.bond[:2]], E_per_site=e, error_vs_bethe=e - bethe, gauge_error=g.history[-1]['error'], iterations=len(g.history), xi_spin_sites=xi, seconds=time.perf_counter()-t0)
    res['chain'].append(row); print(f'  D {row["D"]}: e {e:.12f}, minus Bethe {e-bethe:+.2e}, gauge error {row["gauge_error"]:.1e} ({row["iterations"]} it), xi(S=1) {xi:.1f} sites', flush=True)
    g.release(); del g, ex, eng
json.dump(res, open(outp, 'w'), indent=1, default=float)

# (2) even-layer regression
if kw.get('yc8'):
    st = pickle.load(open(kw['yc8'], 'rb')); c = st['c']; m5 = ed.Model(ed.kagome_cylinder(5, c)); geo8 = ug.Geometry(m5, 4, r0=4); cell8 = umps.Cell(ed, m5, [4, 5, 6, 7])
    u = umps.Uniform(cell8, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    g = ug.UniformGPU(geo8, st['dims']).from_host(u); g.environments(tol=1e-12); e8 = g.e/(6*c)
    ex = xg.ExcitationGPU(g, (1, 0)); w, _, info = ex.lowest(0.0, k=1, tol=1e-7, maxit=900, level_tol=1e-12)
    res['yc8_regression'] = dict(E_per_spin=e8, stored=-0.438109080, level_K0_p0=float(w[0]), stored_level=0.18249021, lhalf=geo8.lhalf, host_lhalf=cell8.lhalf)
    print(f'YC8 regression: e {e8:.9f} (stored -0.438109080), level {float(w[0]):.8f} (stored 0.18249021), label shifts {geo8.lhalf}', flush=True)
    g.release(); del g, ex; cp.get_default_memory_pool().free_all_blocks(); json.dump(res, open(outp, 'w'), indent=1, default=float)

# (3) YC6 infinite against finite cylinders
c = 3; m5 = ed.Model(ed.kagome_cylinder(5, c)); geo6 = ug.Geometry(m5, 4, r0=4); cell6 = umps.Cell(ed, m5, [4, 5, 6, 7])
print('YC6: cell offsets', geo6.offset, 'layer label shifts', geo6.lhalf, 'host', cell6.lhalf, flush=True)
res['yc6'] = []
for D in (100, 200):
    t0 = time.perf_counter(); Ef = {}
    for Lx in (6, 8):
        mf = ed.Model(ed.kagome_cylinder(Lx, c)); E, eng, info = ed.ground_state(mf, D, K=0, seed=0); Ef[Lx] = float(E)
        if Lx == 8:
            mid = 4*((mf.n//2)//4); dims = [sym_dims(umps.dims_from_finite(eng, mid+a), c, int(mf.lat.offset[mid+a]) % 2) for a in range(4)]
        del eng
    bulk = (Ef[8] - Ef[6])/(2*3*c)
    u = umps.Uniform.random(cell6, dims, seed=1); g = ug.UniformGPU(geo6, u.dims).from_host(u); g.vumps(tol=1e-9, maxit=3000, etol=1e-12, err_cap=1e-5)
    e6 = g.e/(6*c); row = dict(D=D, bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], E_per_spin_infinite=e6, finite=Ef, bulk_from_finite=bulk, difference=e6 - bulk,
                               gauge_error=g.history[-1]['error'], iterations=len(g.history), seconds=time.perf_counter()-t0)
    res['yc6'].append(row); print(f'  D {D}: infinite e {e6:.9f} (gauge error {row["gauge_error"]:.1e}, {row["iterations"]} it); finite E(6) {Ef[6]:.8f}, E(8) {Ef[8]:.8f}, bulk {bulk:.9f}, difference {e6-bulk:+.1e}', flush=True)
    g.release(); del g; json.dump(res, open(outp, 'w'), indent=1, default=float)
print('test_odd_layers: done', flush=True)
