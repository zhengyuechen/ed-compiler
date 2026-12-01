#!/usr/bin/env python3
"""The two lowest levels of a sector at a larger bond dimension, started from a saved pair (e.g. a left-heavy triplet L
and its mirror image R).  State 0: L continued at D; state 1: R continued at D as the lowest state orthogonal to state 0
(penalty w = 4).  Both with the standard expansion ladder run twice, then closing sweeps until no layer solve ends above
its tolerance and the energy moves by less than 2e-7 (at most 12).  Then the 2 x 2 overlap and Hamiltonian matrices and
the two Ritz levels with their layer S_z (edc_dmrg_combine), and the overlaps of both new states with L and R.

    pair_at_D.py Lx c D outdir L.npz R.npz            GPU back end v3r
Memory options (environment): EXCITED_MAXIT=24 caps the Krylov block of a layer solve at 24 vectors; EXCITED_HOST=1 keeps the
stored states in host memory (one layer on the device per use).  Defaults: 40 vectors, stored states on the device."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_excited as ex, edc_dmrg_gpu3r as e3r, edc_dmrg_combine as cb

Lx, c, D = (int(v) for v in sys.argv[1:4]); out = sys.argv[4]; L, R = sys.argv[5], sys.argv[6]; os.makedirs(out, exist_ok=True)
model = ed.Model(ed.kagome_cylinder(Lx, c)); tol = 3e-5; S = dict(D=D, L=os.path.basename(L), R=os.path.basename(R), states={}); cls = ex.excited(e3r.DMRGGPU3r, maxit=int(os.environ.get('EXCITED_MAXIT', '40')), host_stored=os.environ.get('EXCITED_HOST', '0') == '1')


def converge(eng, orth):
    hist = []
    for al in list(ed.ALPHAS) + list(ed.ALPHAS):
        eng.sweep(D, al, tol if al > 0 else tol/30); hist.append(eng.last['E'] if orth else eng.stats['energies'][-1])
    extra = 0
    while extra < 12 and not (e3r.cap_table(eng)[-1]['above_tolerance'] == 0 and abs(hist[-1]-hist[-2]) < 2e-7):
        eng.sweep(D, 0.0, tol/30); hist.append(eng.last['E'] if orth else eng.stats['energies'][-1]); extra += 1
    return hist, extra


names = []
for k, (src, orth) in enumerate(((L, []), (R, [os.path.join(out, 'state0.npz')]))):
    t0 = time.perf_counter(); eng = st.load_state(src, model, cls=cls)
    for f in orth:
        eng.orthogonal_to(f, 4.0)
    hist, extra = converge(eng, bool(orth)); tab = e3r.cap_table(eng)[-1]; E = st.energy(eng, 0)[0]
    ovL, ovR = ex.state_overlap(eng, L), ex.state_overlap(eng, R); sz = st.layer_sz(eng); g = os.path.join(out, f'state{k}.npz')
    st.save_state(eng, g, D=D, started_from=os.path.basename(src), orthogonal_to=[os.path.basename(x) for x in orth], schedule='ladder twice + closings', script='pair_at_D.py')
    S['states'][f'state{k}'] = dict(E=E, last_change=hist[-1]-hist[-2], closing_sweeps_added=extra, solves_above_tolerance_last_sweep=tab['above_tolerance'],
                                    overlap_L=ovL, overlap_R=ovR, layer_sz=sz, seconds=time.perf_counter()-t0)
    json.dump(S, open(os.path.join(out, 'pair.json'), 'w'), indent=1); names.append(g)
    print(f'state{k} (from {os.path.basename(src)}): D {D}: E = {E:.8f} (last change {hist[-1]-hist[-2]:+.1e}, +{extra} closings, {tab["above_tolerance"]} solves above tolerance); '
          f'<L|.> {ovL:+.4f}, <R|.> {ovR:+.4f}; {time.perf_counter()-t0:.0f} s')
    print('   S_z per ring: ' + ' '.join(f'{x:+.3f}' for x in sz[0::2])); print('   S_z between:  ' + ' '.join(f'{x:+.3f}' for x in sz[1::2]), flush=True)
    del eng; cp.get_default_memory_pool().free_all_blocks()
r = cb.subspace(model, names, cls=e3r.DMRGGPU3r); cp.get_default_memory_pool().free_all_blocks()
prof, Z = cb.ritz_profiles(model, names, np.array(r['vectors']), cls=e3r.DMRGGPU3r)
S.update(S_matrix=r['S'], H_matrix=r['H'], checks=r['checks'], ritz_levels=r['levels'], ritz_vectors=r['vectors'], ritz_layer_sz=prof.tolist())
json.dump(S, open(os.path.join(out, 'pair.json'), 'w'), indent=1)
print(f'<0|1> = {r["S"][0][1]:+.2e}; Ritz levels ' + ' '.join(f'{x:.8f}' for x in r['levels']) + f'; splitting {r["levels"][1]-r["levels"][0]:.6f}; checks {r["checks"]:.1e}')
for k in range(len(r['levels'])):
    p = prof[k]; n = len(p); print(f'Ritz {k}: left half {p[:n//2].sum():.3f}, right half {p[n//2+1:].sum():.3f}, asymmetry {np.abs(p-p[::-1]).max():.3f}')
print('done')
