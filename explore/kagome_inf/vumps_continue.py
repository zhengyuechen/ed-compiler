#!/usr/bin/env python3
"""Continue VUMPS on a saved infinite YC state at fixed sector sizes until it converges, in rounds, recording after each
round what branches.py records (energy from VUMPS and from the bond classes, gauge error, delta_ring, delta_mid,
entropies, xi in sectors (0,0) and (1,0)) (YC10 at D = 800 stopped at 1500 iterations, error 1.2e-4).

    vumps_continue.py ENGINE_DIR state.pkl OUT.json [rounds=4] [maxit=1500] [tol=1e-8] [save=path.pkl]"""
import sys, os, json, time, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, '..', 'kagome_gap')); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps
from yc_uniform import bond_classes

st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; outp = sys.argv[3]; kw = dict(a.split('=', 1) for a in sys.argv[4:])
if 2*c > 10:                                                       # rings of more than 10 spins (YC12: 12): dense layer basis up to 12 spins (big_layers)
    sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus')); import big_layers; big_layers.enable(ed, 12)
rounds = int(kw.get('rounds', 4)); maxit = int(kw.get('maxit', 1500)); tol = float(kw.get('tol', 1e-8)); save = kw.get('save'); want_xi = kw.get('xi', '1') == '1'; lean = kw.get('lean', '0') == '1'; krylov = int(kw.get('krylov', 40))   # xi=0: no transfer spectra (memory at large D)
m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
res = dict(state=sys.argv[2], c=c, rounds=[])


def entropy(u):
    out = []
    for l in range(4):
        s = np.concatenate([np.linalg.svd(Cm, compute_uv=False) for Cm in u.C[l].values() if Cm.size]); p = s**2/np.sum(s**2); p = p[p > 1e-300]
        out.append(float(-np.sum(p*np.log(p))))
    return out


for r in range(rounds):
    t0 = time.perf_counter(); g = ug.UniformGPU(geo, u.dims, batched=not lean).from_host(u); g.vumps(tol=tol, maxit=maxit, etol=1e-11, err_cap=1e-6, krylov=krylov)
    u = g.to_host(cell); cls, eb = bond_classes(u, m5)
    r0 = (cls['ring 0 / +'] + cls['ring 0 / -'])/2; r1 = (cls['ring 1 / +'] + cls['ring 1 / -'])/2
    dm = (cls['0 > layer'] + cls['layer > 1']) - (cls['1 > layer'] + cls['layer > 0']); xi = {}
    for sg in (((0, 0), (1, 0)) if want_xi else ()):
        ex = xg.ExcitationGPU(g, sg); ev, acc = xg.transfer_spectrum(ex, k=4); a = np.sort(np.abs(ev))[::-1]
        lead = a[1] if sg == (0, 0) else a[0]; xi[f'{sg[0]}:{sg[1]}'] = float(-1/np.log(lead)) if 0 < lead < 1 else float('inf'); del ex
    rec = dict(round=r, bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], E_per_spin=g.e/nsp, E_per_spin_from_bonds=eb, error=g.history[-1]['error'],
               iterations=len(g.history), stop=getattr(g, 'stop', None), delta_ring=r0 - r1, delta_mid=dm, classes=cls, entropies=entropy(u), xi=xi, seconds=time.perf_counter()-t0)
    res['rounds'].append(rec); json.dump(res, open(outp, 'w'), indent=1, default=float)
    print(f'round {r}: e {rec["E_per_spin"]:.10f} (bond classes {eb:.10f}), error {rec["error"]:.1e} ({rec["iterations"]} it, {rec["stop"]}), delta_ring {rec["delta_ring"]:+.4e}, '
          f'delta_mid {dm:+.3e}, S {[round(x, 4) for x in rec["entropies"]]}, xi {xi}, {rec["seconds"]:.0f} s', flush=True)
    g.release(); del g; cp.get_default_memory_pool().free_all_blocks()
    if save:
        pickle.dump(dict(dims=u.dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, e=rec['E_per_spin']*nsp, c=c), open(save, 'wb'))
    if rec['error'] <= 10*tol:
        break
print('vumps_continue: done', flush=True)
