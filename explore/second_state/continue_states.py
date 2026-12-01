#!/usr/bin/env python3
"""Continue saved states at a larger bond dimension: each file is read back and swept at D with the standard expansion
ladder run twice, then closing sweeps until no layer solve ends above its tolerance and the energy moves by less than
2e-7 (at most 12) -- the schedule the H100 adaptive line found to stop within 1e-6 of the best known energy on YC8 56.

    continue_states.py Lx c D outdir file.npz [file.npz ...]       GPU back end v3r; outputs outdir/<name>_D<D>.npz

Per state: energy, closing sweeps, solves above tolerance in the last sweep, overlap with the state it started from,
<S_z> per layer.  Summary in outdir/continue.json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_excited as ex, edc_dmrg_gpu3r as e3r

Lx, c, D = (int(v) for v in sys.argv[1:4]); out = sys.argv[4]; files = sys.argv[5:]; os.makedirs(out, exist_ok=True)
model = ed.Model(ed.kagome_cylinder(Lx, c)); tol = 3e-5; S = dict(D=D, states={})
for f in files:
    t0 = time.perf_counter(); name = os.path.basename(f)[:-4]; eng = st.load_state(f, model, cls=e3r.DMRGGPU3r); assert eng.loaded['centre'] == 0
    hist = []
    for al in list(ed.ALPHAS) + list(ed.ALPHAS):
        eng.sweep(D, al, tol if al > 0 else tol/30); hist.append(eng.stats['energies'][-1])
    extra = 0
    while extra < 12 and not (e3r.cap_table(eng)[-1]['above_tolerance'] == 0 and abs(hist[-1]-hist[-2]) < 2e-7):
        eng.sweep(D, 0.0, tol/30); hist.append(eng.stats['energies'][-1]); extra += 1
    tab = e3r.cap_table(eng)[-1]; E = st.energy(eng, 0)[0]; ov = ex.state_overlap(eng, f); sz = st.layer_sz(eng)
    g = os.path.join(out, f'{name}_D{D}.npz'); st.save_state(eng, g, D=D, continued_from=os.path.basename(f), schedule='ladder twice + closings', script='continue_states.py')
    S['states'][name] = dict(file=os.path.basename(g), E=E, E_start=eng.loaded['energy'], last_change=hist[-1]-hist[-2], closing_sweeps_added=extra,
                             solves_above_tolerance_last_sweep=tab['above_tolerance'], overlap_with_start=ov, layer_sz=sz, seconds=time.perf_counter()-t0)
    json.dump(S, open(os.path.join(out, 'continue.json'), 'w'), indent=1)
    print(f'{name}: D {D}: E = {E:.8f} (start {eng.loaded["energy"]:.8f}; last change {hist[-1]-hist[-2]:+.1e}, +{extra} closings, {tab["above_tolerance"]} solves above tolerance); '
          f'overlap with the start {ov:+.4f}; {time.perf_counter()-t0:.0f} s')
    print('   S_z per ring: ' + ' '.join(f'{x:+.3f}' for x in sz[0::2])); print('   S_z between:  ' + ' '.join(f'{x:+.3f}' for x in sz[1::2]), flush=True)
    del eng; cp.get_default_memory_pool().free_all_blocks()
print('done')
