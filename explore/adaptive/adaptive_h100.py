#!/usr/bin/env python3
"""Shorter expansion ladder with the production closing rule, on the frozen GPU engine (v3r-state), and the check of a
premature stop: the state where the rule stopped, continued with the full standard schedule.

    adaptive_h100.py ENGINE_DIR KG_CODE_DIR Lx c D out.json sz=0 K=0 start=random|A|B seed=0 ladder=standard|1e-3,1e-4|...
                     [challenge=1] [continue=1] [save=DIR] [free=1]

ENGINE_DIR  frozen v3r-state (edc.dmrg.gpu.DMRGGPU3r: v3 arithmetic plus a record of every layer solve; save/load);
KG_CODE_DIR the kagome gap scripts (profiles.py: <S_z> per layer and energy of every row of bonds).

Schedule of a run ("main"), the same as explore/kagome_gap/kg_run2.py except for the ladder:
  start=random  two warm-up sweeps at D/4, D/2 (expansion 1e-2, noise 1e-2), as edc.dmrg.gpu.run;
  start=A / B   four sweeps at max(64, D/4) on the patterned Hamiltonian (rows of bonds 30 % stronger / weaker on even
                rings), copied into the uniform model, as kg_run2.run_from;
  ladder        expansion sweeps at D (tolerance 3e-5): 'standard' = edc.dmrg.layer.ALPHAS without its two closing sweeps;
  closing       two sweeps without expansion (tolerance 1e-6), then the closing rule of kg_run2 with close=10: further
                sweeps until the last sweep has no solve above tolerance at the Krylov cap and the energy moved < 1e-7.
The time of "main" runs from the construction of the engine to the end of the last closing sweep (as kg_run2's
'seconds'); state files and profiles are timed apart.
  challenge=1   the saved end state again, one sweep with expansion 1e-4, then the same closing (the outside package's
                re-expansion check);
  continue=1    the saved end state again, the full standard ladder and the same closing: how far the stopped state
                still moves (energy, <S_z> per layer, energy of every row of bonds);
  free=1        the memory pool's cached blocks are freed after every sweep (inside the timed part; the arithmetic is
                unchanged)."""
import sys, os, json, time
from fractions import Fraction
V, KG = sys.argv[1], sys.argv[2]; sys.path.insert(0, V); sys.path.insert(0, KG)
import numpy as np
import edc.dmrg.layer as ed, edc.dmrg.gpu as eg, edc.dmrg.gpu as e3r, edc.dmrg.state as st
import cupy as cp
from profiles import profiles

Lx, c, D = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); out = sys.argv[6]
opt = dict(a.split('=', 1) for a in sys.argv[7:])
sz, K, seed, start = int(opt.get('sz', 0)), int(opt.get('K', 0)), int(opt.get('seed', 0)), opt.get('start', 'random')
lad = opt.get('ladder', 'standard'); LADDER = [a for a in ed.ALPHAS if a > 0] if lad == 'standard' else [float(x) for x in lad.split(',')]
save = opt.get('save'); FREE = opt.get('free') == '1'; cls = e3r.DMRGGPU3r; pool = cp.get_default_memory_pool(); CLOSE, EPS = 10, 1e-7
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; nup = N//2 + sz


def lattice_rows(row):
    """kg_run2.lattice: ed.kagome_cylinder(Lx, c) with the coupling of every row of bonds given by row(kind, ring)."""
    layers = []; bonds = []
    for j in range(Lx):
        lr = len(layers); layers.append([Fraction(n, 2) for n in range(2*c)])
        bonds += [(lr, n, lr, (n+1) % (2*c), row('ring', j)) for n in range(2*c)]
        if j+1 < Lx:
            off = Fraction(1, 4) if j % 2 == 0 else Fraction(3, 4); layers.append([i+off for i in range(c)])
            for i in range(c):
                for dy in (Fraction(-1, 4), Fraction(1, 4)):
                    n = int(((i+off+dy) % c)*2); bonds.append((lr, n, lr+1, i, row('out', j))); bonds.append((lr+1, i, lr+2, n, row('in', j+1)))
    return ed.Lattice(c, layers, bonds, Fraction(1, 2), f'kagome cylinder YC{2*c}, {Lx} rings')


assert sorted(lattice_rows(lambda k, r: 1.0).global_bonds()) == sorted(lat.global_bonds())


def sync():
    cp.cuda.Device().synchronize()


def sweep(eng, rows, Dm, al, tol, noise, phase):
    ts = time.perf_counter(); E = float(eng.sweep(Dm, al, tol, noise=noise)); sync()
    if FREE:                                                           # return the pool's cached blocks to the card after every sweep
        pool.free_all_blocks()
    cap = e3r.cap_table(eng)[-1]
    rows.append(dict(phase=phase, D=Dm, expansion=al, tol=tol, E=E, seconds=time.perf_counter()-ts, above_tolerance=cap['above_tolerance'],
                     used_all=cap['used_all'], largest_ratio=cap['largest_ratio'], largest_bond=max(eng.bond_sizes())))
    return E


def close(eng, rows, phase):
    """Two closing sweeps, then kg_run2's rule (close=10): stop when no solve of the last sweep ends above tolerance at
    the cap and the energy moved by less than 1e-7."""
    E = sweep(eng, rows, D, 0.0, 1e-6, 0.0, phase+'-close'); E = sweep(eng, rows, D, 0.0, 1e-6, 0.0, phase+'-close'); n = 0
    while n < CLOSE:
        if n and rows[-1]['above_tolerance'] == 0 and abs(E-Eold) < EPS:
            break
        Eold = E; E = sweep(eng, rows, D, 0.0, 1e-6, 0.0, phase+'-rule'); n += 1
    return E, n


def start_engine(rows):
    if start == 'random':
        eng = cls(model, nup, K, seed=seed)
        for Dw in (max(min(D, 64), D//4), max(min(D, 64), D//2)):
            sweep(eng, rows, Dw, 1e-2, 3e-5, 1e-2, 'warm-up')
        return eng
    sgn = 1.0 if start == 'A' else -1.0
    pat = ed.Model(lattice_rows(lambda kind, ring: 1.0 + 0.3*sgn*(1 if ring % 2 == 0 else -1)))
    Dw = max(64, D//4); ts = time.perf_counter(); _, src, _ = eg.run(pat, Dw, nup=nup, K=K, cls=cls, sweeps=4, seed=seed, log=None); sync()
    rows.append(dict(phase='pattern', D=Dw, seconds=time.perf_counter()-ts))
    eng = cls(model, nup, K, seed=seed); n = eng.n
    for r in range(n+1):
        eng.bond[r].dims[:] = src.bond[r].dims
    for r in range(n):
        eng.plan[r] = ed.Plan(model, r, eng.bond[r], eng.bond[r+1]); eng.M[r] = src.M[r].copy()
    for r in range(n-1, 0, -1):
        eng._grow_right(r)
    del src
    return eng


def finish(eng, E, tag):
    """State file (main run only, needed to restart from it) and profiles of an end state; both timed apart."""
    ts = time.perf_counter(); path = None
    if save and tag == 'main':
        path = os.path.join(save, f'{os.path.basename(out)[:-5]}_{tag}.npz'); st.save_state(eng, path, D=D, seed=seed, start=start, ladder=lad, phase=tag, energy=E)
    t_save = time.perf_counter()-ts; ts = time.perf_counter(); pr = profiles(eng, D, nup, E); t_prof = time.perf_counter()-ts
    peak = getattr(eng, 'peak', 0)/2**30
    return dict(E=E, state_file=path, save_seconds=t_save, profile_seconds=t_prof, peak_pool_GiB=peak, layer_sz=pr['layer_sz'], rows=pr['rows'],
                row_sum_minus_E=pr['row_sum_minus_E'], ring_mismatch=pr['ring_mismatch'])


def differences(a, b):
    za, zb = np.array(a['layer_sz']), np.array(b['layer_sz']); ra, rb = np.array([q['E'] for q in a['rows']]), np.array([q['E'] for q in b['rows']])
    return dict(energy=b['E']-a['E'], layer_sz=float(np.abs(za-zb).max()), rows=float(np.abs(ra-rb).max()))


res = dict(lattice=lat.name, N=N, c=c, Lx=Lx, D=D, Sz=sz, K=K, seed=seed, start=start, ladder=LADDER, engine='dmrg-gpu-v3r-state (ce9c9b9)',
           device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), job=os.environ.get('SLURM_JOB_ID', ''))
rows = []; t0 = time.perf_counter(); eng = start_engine(rows)
for al in LADDER:
    sweep(eng, rows, D, al, 3e-5, 0.0, 'ladder')
E, nrule = close(eng, rows, 'main'); res['main'] = dict(seconds=time.perf_counter()-t0, sweeps=rows, rule_sweeps=nrule, **finish(eng, E, 'main'))
print(f"{lat.name} D {D} S_z {sz} K {K} start {start} seed {seed} ladder {lad}: E = {E:.10f} after {len(rows)} sweeps ({nrule} by the rule), "
      f"{res['main']['seconds']:.1f} s; last sweep {rows[-1]['above_tolerance']} solves above tolerance", flush=True)
del eng; pool.free_all_blocks(); json.dump(res, open(out, 'w'), indent=1)
for key, ladder in (('challenge', [1e-4]), ('continue', [a for a in ed.ALPHAS if a > 0])):
    if opt.get(key) != '1' or not save:
        continue
    ts = time.perf_counter(); eng = st.load_state(res['main']['state_file'], model, cls=cls, seed=seed); sync(); t_load = time.perf_counter()-ts
    rows = []; ts = time.perf_counter()
    for al in ladder:
        sweep(eng, rows, D, al, 3e-5, 0.0, key)
    E, nrule = close(eng, rows, key); sec = time.perf_counter()-ts
    res[key] = dict(seconds=sec, load_seconds=t_load, sweeps=rows, rule_sweeps=nrule, **finish(eng, E, key)); res[key]['change'] = differences(res['main'], res[key])
    d = res[key]['change']
    print(f"   {key}: E = {E:.10f} ({d['energy']:+.2e}), {len(rows)} sweeps, {sec:.1f} s; max change of layer S_z {d['layer_sz']:.1e}, of a row of bonds {d['rows']:.1e}", flush=True)
    del eng; pool.free_all_blocks(); json.dump(res, open(out, 'w'), indent=1)
