#!/usr/bin/env python3
"""Further states of one sector orthogonal to saved ones, one after the other (each also orthogonal to the ones made
before it in this run).  Same schedule and convergence rule as two_states.py (standard schedule, then closing sweeps
until no layer solve ends above its tolerance and the energy moves by less than 2e-7, at most 12).

    EDC_ENGINE=<frozen copy> EDC_MAXIT=24 EDC_HOST_STORED=1 kg_more.py Lx c D outdir name:seed[,name:seed ...] base.npz [base.npz ...]       GPU back end v3r, weight 4

Per state: energy <psi|H|psi> (H alone), overlaps with the base states and the earlier ones, <S_z> per layer, the
single-layer residuals of the last sweep (for H + penalty, the operator the solves minimise), saved as outdir/name.npz,
summary in outdir/more_states.json.
kg_more.py = more_states.py of tag dmrg-gpu-v3x2 with the engine taken from EDC_ENGINE and the two memory options of
edc_dmrg_excited.excited (maxit, host_stored) from the environment; nothing else changed."""
import sys, os, json, time
sys.path.insert(0, os.environ['EDC_ENGINE'])                              # a frozen engine copy (e.g. dmrg_gpu/v3x2)
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_excited as ex, edc_dmrg_gpu3r as e3r

Lx, c, D = (int(v) for v in sys.argv[1:4]); out = sys.argv[4]; jobs = [(x.split(':')[0], int(x.split(':')[1])) for x in sys.argv[5].split(',')]; base = sys.argv[6:]
os.makedirs(out, exist_ok=True); model = ed.Model(ed.kagome_cylinder(Lx, c)); cls = ex.excited(e3r.DMRGGPU3r, maxit=int(os.environ.get('EDC_MAXIT', 40)), host_stored=os.environ.get('EDC_HOST_STORED', '0') == '1'); tol = 3e-5; wt = 4.0; h0 = st.read_head(base[0])
files = {os.path.basename(f)[:-4]: f for f in base}; S = dict(D=D, weight=wt, base=list(files), states={})
for name, seed in jobs:
    t0 = time.perf_counter(); eng = cls(model, h0['nup'], h0['K'], seed=seed)
    for f in files.values():
        eng.orthogonal_to(f, wt)
    hist = []
    for Dw, al, tl, nz in [(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)] + [(D, al, tol if al > 0 else tol/30, 0.0) for al in ed.ALPHAS]:
        eng.sweep(Dw, al, tl, noise=nz); hist.append(eng.last['E'])
    extra = 0
    while extra < 12 and not (e3r.cap_table(eng)[-1]['above_tolerance'] == 0 and abs(hist[-1]-hist[-2]) < 2e-7):
        eng.sweep(D, 0.0, tol/30); hist.append(eng.last['E']); extra += 1
    tab = e3r.cap_table(eng)[-1]; E, nrm, res = st.energy(eng, 0); ov = {k: ex.state_overlap(eng, f) for k, f in files.items()}; sz = st.layer_sz(eng)
    last = [e for e in eng.reslog if e['sweep'] == eng.sweep_no]
    files[name] = os.path.join(out, name + '.npz'); st.save_state(eng, files[name], D=D, seed=seed, orthogonal_to=list(ov), weight=wt, script='more_states.py')
    S['states'][name] = dict(seed=seed, E=E, last_change=hist[-1]-hist[-2], closing_sweeps_added=extra, solves_above_tolerance_last_sweep=tab['above_tolerance'],
                             largest_local_residual_last_sweep=max(e['residual'] for e in last), tolerance=tab['tolerance'], overlaps=ov, layer_sz=sz, seconds=time.perf_counter()-t0)
    json.dump(S, open(os.path.join(out, 'more_states.json'), 'w'), indent=1)
    print(f'{name} seed {seed} D {D}: E = {E:.8f} (last change {hist[-1]-hist[-2]:+.1e}, +{extra} closing sweeps, {tab["above_tolerance"]} solves above tolerance, '
          f'largest single-layer residual {S["states"][name]["largest_local_residual_last_sweep"]:.1e} / tolerance {tab["tolerance"]:.1e})  {time.perf_counter()-t0:.0f} s')
    print('   overlaps: ' + '  '.join(f'{k} {v:+.4f}' for k, v in ov.items()))
    print('   S_z per ring: ' + ' '.join(f'{x:+.3f}' for x in sz[0::2])); print('   S_z between:  ' + ' '.join(f'{x:+.3f}' for x in sz[1::2]), flush=True)
    del eng; cp.get_default_memory_pool().free_all_blocks()
print('done')
