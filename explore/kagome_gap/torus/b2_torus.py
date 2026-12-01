#!/usr/bin/env python3
"""Kagome gap stage 6 (periodic tori): block2 DMRG with SU(2) multiplets on a torus given as a bond list (torus_geom.py).

    b2_torus.py bonds.json S threads out.json M1[xN1],M2[xN2],... [sweeps=4] [dir=scratch] [resume=1] [first=10] [mem_gb=40] [thr=1e-8]

One total spin S (0 or 1), exact by construction.  Schedule: a warm-up of `first` sweeps at M1 with noise 1e-4 -> 1e-5,
then for every M of the list `sweeps` two-site sweeps (MxN: N sweeps at this M; noise 1e-5 in the first of them when M grew,
then none; Davidson threshold thr).  A stage at an M that is already in the record adds sweeps to it.  Recorded per sweep: M, energy, largest discarded weight of the sweep, wall time.  After every M the
record is written to out.json and a copy of the MPS is kept in `dir` (tag SAVE), so a later call with resume=1 and larger M
continues from it (the warm-up is then skipped).  The energy at a given M is the lowest energy of its sweeps; the discarded weight
quoted with it is that of the last sweep at this M (the usual abscissa of an extrapolation in the truncation error)."""
import sys, os, json, time
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

spec = json.load(open(sys.argv[1])); N = spec['N']; S = int(sys.argv[2]); th = int(sys.argv[3]); out = sys.argv[4]; kw = dict(a.split('=') for a in sys.argv[6:]); nsw = int(kw.get('sweeps', 4)); thr = float(kw.get('thr', 1e-8))
stages = [(int(x.split('x')[0]), int(x.split('x')[1]) if 'x' in x else nsw) for x in sys.argv[5].split(',')]; Ms = [m for m, _ in stages]; first = int(kw.get('first', 10)); resume = kw.get('resume', '0') == '1'
scratch = kw.get('dir', os.path.join(os.environ.get('B2_SCRATCH', '.'), f'b2t-{os.getpid()}')); os.makedirs(scratch, exist_ok=True)
t0 = time.perf_counter()
drv = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2, n_threads=th, stack_mem=int(kw.get('mem_gb', 40)) << 30)
drv.initialize_system(n_sites=N, heis_twos=1, spin=2*S); b = drv.expr_builder()
for i, j, J in spec['bonds']:
    b.add_term('(T+T)0', [min(i, j), max(i, j)], -np.sqrt(3)/2*J)
mpo = drv.get_mpo(b.finalize(adjust_order=False), iprint=0)
res = json.load(open(out)) if resume and os.path.exists(out) else dict(N=N, name=spec['name'], order=spec.get('order'), S=S, threads=th, sweeps=[], levels=[])
if resume and res['sweeps']:
    ket = drv.copy_mps(drv.load_mps(tag='SAVE'), tag='KET'); warm = 0
else:
    ket = drv.get_random_mps(tag='KET', bond_dim=min(Ms[0], 250), nroots=1); warm = first
print(f'{spec["name"]} S={S} threads {th} MPO built in {time.perf_counter()-t0:.0f} s; resume {resume and bool(res["sweeps"])}', flush=True)
prev = res['sweeps'][-1]['M'] if res['sweeps'] else 0
for M, nM in stages:
    n = nM + (warm if M == Ms[0] else 0); grew = M > prev
    if M == Ms[0] and warm:
        noises = [1e-4]*(warm//2) + [1e-5]*(warm - warm//2) + [0]*nM; dims = [min(M, 250)]*2 + [min(M, 500)]*2 + [M]*(n - 4)
    else:
        noises = ([1e-5] if grew else [0]) + [0]*(n - 1); dims = [M]*n
    t1 = time.perf_counter()
    drv.dmrg(mpo, ket, n_sweeps=n, bond_dims=dims, noises=noises, thrds=[thr]*n, cutoff=0, iprint=1, tol=0)
    bd, dw, en = drv.get_dmrg_results(); dt = (time.perf_counter() - t1)/len(en)
    for k in range(len(en)):
        res['sweeps'].append(dict(M=int(bd[k]), E=float(np.ravel(en[k])[0]), discarded=float(dw[k]), noise=float(noises[k]), seconds_per_sweep=dt))
    for s in res['sweeps'][-len(en):]: s['thr'] = thr
    own = [s for s in res['sweeps'] if s['M'] == M and s['noise'] == 0] or res['sweeps'][-1:]
    res['levels'] = [l for l in res['levels'] if l['M'] != M] + [dict(M=M, E=min(s['E'] for s in own), discarded=own[-1]['discarded'], last_change=own[-1]['E'] - (own[-2]['E'] if len(own) > 1 else float('nan')), sweeps_without_noise=len(own),
                                                                 seconds_per_sweep=dt, wall_total=time.perf_counter() - t0)]
    drv.copy_mps(ket, tag='SAVE'); json.dump(res, open(out, 'w')); prev = M
    print(json.dumps(res['levels'][-1]), flush=True)
print('done', time.perf_counter() - t0, 's', flush=True)
