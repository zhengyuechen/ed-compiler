#!/usr/bin/env python3
"""Translation breaking on infinite YC(2c): two branches that differ by one ring (screw translation
x + 1 ring, y + 1/2) carry opposite bond modulation inside the two-ring cell.  Are they degenerate, and does the
modulation survive growing D (real breaking) or fade (finite-D / initialisation artefact)?

    branches.py ENGINE_DIR OUT.json c D0 [ladder=D1,D2,...] [bias=0.05] [seeds=2] [tol=1e-8] [maxit=1500] [save=DIR] [grow=random1,finite] [only=plus|minus|none]

At D0 (sector sizes from a finite cylinder, as yc_uniform_gpu grow=finite): random starts (seeds), and two biased
starts: VUMPS on the model with ring-bond couplings 1 + b (even rings) and 1 - b (odd rings), b = +bias and -bias,
then VUMPS on the uniform model from that state.  Every candidate: energy per spin, gauge error, bond classes,
delta_ring = mean(ring 0 bonds) - mean(ring 1 bonds), delta_mid = (0>layer + layer>1) - (1>layer + layer>0) (the screw
maps each term onto the subtracted one), entanglement entropies, correlation lengths (transfer matrix, sectors (0,0)
second eigenvalue and (1,0) leading, in two-ring cells).  The two biased branches are then grown separately through
the ladder (spectrum rule) with the same records."""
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
from yc_uniform import sym_dims, bond_classes
from yc_uniform_gpu import spectrum_dims, finite_start, finite_ground_state

outp = sys.argv[2]; c = int(sys.argv[3]); D0 = int(sys.argv[4]); kw = dict(a.split('=', 1) for a in sys.argv[5:])
if 2*c > 10:                                                       # rings of more than 10 spins (YC12): dense layer basis up to 12 spins (big_layers)
    sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus')); import big_layers; big_layers.enable(ed, 12)
ladder = [int(x) for x in kw['ladder'].split(',')] if kw.get('ladder') else []; bias = float(kw.get('bias', 0.05)); seeds = int(kw.get('seeds', 2))
tol = float(kw.get('tol', 1e-8)); maxit = int(kw.get('maxit', 1500)); save = kw.get('save')
only = kw.get('only'); lean = kw.get('lean', '0') == '1'; growc = set(kw.get('grow', '').split(',')) - {''}   # grow=random1,finite,...: these D0 candidates grown too (each its own lineage); only=none: no biased branches                  # 'plus' or 'minus': grow only that biased branch
flip = kw.get('flip', '0') == '1'      # only the minus branch, with the other bond-charge structure: label sets centred at -1/2 (even
                                       # offsets) and 0 (odd offsets) instead of 0 and 1/2; the one-ring translate of a state of the first
                                       # structure lives in the second (the ring + its layer hold 9 spins, an odd number)


def biased_cylinder(Lx, c, b):
    """kagome_cylinder(Lx, c) with the bonds inside ring j scaled by 1 + b (j even) or 1 - b (j odd)."""
    lat = ed.kagome_cylinder(Lx, c); bonds = []
    ring_of = {}; r = 0
    for l, ys in enumerate(lat.layers):
        if len(ys) == 2*c:
            ring_of[l] = r; r += 1
    for l, bl in enumerate(lat.intra):
        f = (1 + b) if ring_of.get(l, 1) % 2 == 0 else (1 - b)
        bonds += [(l, a, l, bb, J*(f if l in ring_of else 1.0)) for a, bb, J in bl]
    for l, bl in enumerate(lat.inter):
        bonds += [(l, a, l+1, bb, J) for a, bb, J in bl]
    return ed.Lattice(c, lat.layers, bonds, lat.y0, lat.name + f', ring bonds 1 +- {b}')


m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
res = dict(c=c, lattice=f'infinite YC{2*c}', spins_per_cell=nsp, D0=D0, ladder=ladder, bias=bias, candidates=[], branches={})
dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode(); res['device'] = dev
print(f'YC{2*c} ({nsp} spins per two-ring cell) on {dev}', flush=True)


def entropy(u):
    out = []
    for l in range(4):
        s = np.concatenate([np.linalg.svd(Cm, compute_uv=False) for Cm in u.C[l].values() if Cm.size]); p = s**2/np.sum(s**2); p = p[p > 1e-300]
        out.append(float(-np.sum(p*np.log(p))))
    return out


def observe(g, label, extra=None):
    u = g.to_host(cell); cls, eb = bond_classes(u, m5)
    r0 = (cls['ring 0 / +'] + cls['ring 0 / -'])/2; r1 = (cls['ring 1 / +'] + cls['ring 1 / -'])/2
    dm = (cls['0 > layer'] + cls['layer > 1']) - (cls['1 > layer'] + cls['layer > 0'])
    rec = dict(label=label, bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], E_per_spin=g.e/nsp, iterations=len(g.history), error=g.history[-1]['error'],
               stop=getattr(g, 'stop', None), classes=cls, E_per_spin_from_bonds=eb, delta_ring=r0 - r1, delta_mid=dm, entropies=entropy(u))
    xi = {}
    for sg in ((0, 0), (1, 0)):
        try:
            ex = xg.ExcitationGPU(g, sg); ev, acc = xg.transfer_spectrum(ex, k=4); a = np.sort(np.abs(ev))[::-1]
            lead = a[1] if sg == (0, 0) else a[0]; xi[f'{sg[0]}:{sg[1]}'] = dict(moduli=a.tolist(), xi_cells=float(-1/np.log(lead)) if 0 < lead < 1 else float('inf'))
            del ex
        except Exception as e:                                            # keep the run going; record why
            xi[f'{sg[0]}:{sg[1]}'] = dict(error=repr(e))
    rec['xi'] = xi; rec.update(extra or {})
    cp.get_default_memory_pool().free_all_blocks()
    print(f'  {label}: D {rec["bond_dimensions"]}, e {rec["E_per_spin"]:.10f} (bond classes {eb:.10f}), error {rec["error"]:.1e} ({rec["iterations"]} it, {rec["stop"]}), '
          f'delta_ring {rec["delta_ring"]:+.3e}, delta_mid {rec["delta_mid"]:+.3e}, S {[round(x, 4) for x in rec["entropies"]]}, '
          f'xi(0:0) {xi["0:0"].get("xi_cells", "?")}, xi(1:0) {xi["1:0"].get("xi_cells", "?")}', flush=True)
    return rec, u


def run_vumps(geo_, dims, u0):
    h = ug.UniformGPU(geo_, dims, batched=not lean).from_host(u0); h.vumps(tol=tol, maxit=maxit, etol=1e-10, err_cap=1e-5); return h


# sector sizes from a finite cylinder
rings = int(kw.get('rings', 7)); model = ed.Model(ed.kagome_cylinder(rings, c)); mid = 4*((model.n//2)//4)
t0 = time.perf_counter(); E, eng, info = finite_ground_state(model, D0, gpu=kw.get('fgpu', '1') == '1', K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, mid+a), c, int(model.lat.offset[mid+a]) % 2) for a in range(4)]
res['finite'] = dict(rings=rings, E=float(E), seconds=time.perf_counter()-t0, dims=[int(sum(d.values())) for d in dims]); print(f'finite cylinder {rings} rings at D0: E {float(E):.8f}, sector sizes {res["finite"]["dims"]}', flush=True)
if flip:                                                               # union with the sets moved down by one label: centred half a unit lower
    par = [int(model.lat.offset[mid+a]) % 2 for a in range(4)]
    dims = [sym_dims({k: max(d.get(k, 0), d.get((k[0]+1, k[1]), 0)) for k in set(d) | {(M-1, K) for (M, K) in d}}, c, p - 1) for d, p in zip(dims, par)]
    res['flip'] = True; seeds = 0; print('flip: label sets centred at', [p - 0.5 for p in par], 'sector sizes', [int(sum(d.values())) for d in dims], flush=True)
pre = {}
for sd in range(1, seeds+1):
    t1 = time.perf_counter(); h = run_vumps(geo, dims, umps.Uniform.random(cell, dims, seed=sd)); rec, uc = observe(h, f'random {sd}', dict(seconds=time.perf_counter()-t1)); res['candidates'].append(rec); h.release(); del h
    if f'random{sd}' in growc:
        pre[f'random{sd}'] = (rec, uc)
if not flip:
    fs = finite_start(eng, model, mid, cell, dims); h = run_vumps(geo, dims, fs); rec, uc = observe(h, 'finite start'); res['candidates'].append(rec); h.release(); del h
    if 'finite' in growc:
        pre['finite'] = (rec, uc)
del eng
json.dump(res, open(outp, 'w'), indent=1, default=float)
states = {}
for name, (rec, uc) in pre.items():                                  # candidates grown as their own lineages
    res['branches'][name] = [rec]; states[name] = (None, uc)
for name, b in [x for x in ((('minus', -bias),) if flip else (('plus', bias), ('minus', -bias))) if only is None or x[0] == only]:
    t1 = time.perf_counter(); mb = ed.Model(biased_cylinder(5, c, b)); geob = ug.Geometry(mb, 4, r0=4)
    hb = run_vumps(geob, dims, umps.Uniform.random(cell, dims, seed=11)); eb_ = hb.e/nsp; ub = hb.to_host(umps.Cell(ed, mb, [4, 5, 6, 7])); hb.release(); del hb
    u = umps.Uniform(cell, ub.dims); u.AC, u.AL, u.AR, u.C = ub.AC, ub.AL, ub.AR, ub.C      # same tensors, uniform model
    h = run_vumps(geo, dims, u); rec, u = observe(h, f'branch {name} at D0', dict(bias=b, biased_energy_per_spin=eb_, seconds=time.perf_counter()-t1))
    res['branches'][name] = [rec]; states[name] = (h, u); json.dump(res, open(outp, 'w'), indent=1, default=float)
    h.release()
for name in states:
    _, u = states[name]; Dprev = D0
    hh = ug.UniformGPU(geo, u.dims, batched=not lean).from_host(u); hh.environments(tol=1e-12)
    for D in ladder:
        t1 = time.perf_counter(); dims = spectrum_dims(hh, D, c, shift=-1 if flip else 0); u = hh.to_host(cell); hh.release(); u.grow(dims)
        hh = run_vumps(geo, u.dims, u); rec, u = observe(hh, f'branch {name} D {D}', dict(seconds=time.perf_counter()-t1)); res['branches'][name].append(rec)
        json.dump(res, open(outp, 'w'), indent=1, default=float)
        if save:
            os.makedirs(save, exist_ok=True); pickle.dump(dict(dims=u.dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, e=hh.e, c=c), open(os.path.join(save, f'yc{2*c}_{name}_D{D}.pkl'), 'wb'))
    hh.release(); del hh
print('branches: done', flush=True)
