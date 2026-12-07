#!/usr/bin/env python3
"""Are the different triplets that different starts give two stable levels, or approximations of one?

    two_states.py Lx c nup K D outdir [weight=4] [D2=0]        kagome YC(2c) cylinder with Lx rings; GPU back end v3r

1. candidates: ordinary DMRG from seeds 0, 1, 2 (standard schedule, then closing sweeps until no layer solve ends above
   its tolerance and the energy moves by less than 2e-7); saved; energies, <S_z> per layer, overlaps between them.
2. A = the candidate of lowest energy.  B = lowest state orthogonal to A (penalty w |A><A|), from seeds 11, 12, 13.
3. the lowest state orthogonal to the best B, from seeds 21, 22: does it come back to A?
4. C = lowest state orthogonal to A and the best B (seed 31): the next level.
5. (D2 > 0) A and B once more at bond dimension D2 (A from A's seed, B orthogonal to it), and their overlaps with the
   states of D.
Every state: energy <psi|H|psi>, overlaps with all earlier states (contracted, both normalised), <S_z> per layer, and
whether its last sweep ended converged.  Everything goes to outdir/summary.json as it is produced.
Memory options (environment): EXCITED_MAXIT=24 caps the Krylov block of a layer solve at 24 vectors; EXCITED_HOST=1 keeps the
stored states in host memory (one layer on the device per use).  Defaults: 40 vectors, stored states on the device."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc.dmrg.layer as ed, edc.dmrg.state as st, edc.dmrg.excited as ex, edc.dmrg.gpu as e3r

Lx, c, nup, K, D = (int(v) for v in sys.argv[1:6]); out = sys.argv[6]; wt = float(sys.argv[7]) if len(sys.argv) > 7 else 4.0; D2 = int(sys.argv[8]) if len(sys.argv) > 8 else 0
os.makedirs(out, exist_ok=True); lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); cls = ex.excited(e3r.DMRGGPU3r, maxit=int(os.environ.get('EXCITED_MAXIT', '40')), host_stored=os.environ.get('EXCITED_HOST', '0') == '1'); tol = 3e-5
S = dict(lattice=lat.name, N=lat.N, nup=nup, K=K, D=D, weight=wt, states={}, order=[]); files = {}


def run(name, seed, D, orth=()):
    t0 = time.perf_counter(); eng = cls(model, nup, K, seed=seed)
    for f in orth:
        eng.orthogonal_to(files[f], wt)
    sched = [(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)] + [(D, al, tol if al > 0 else tol/30, 0.0) for al in ed.ALPHAS]
    hist = []
    for Dw, al, tl, nz in sched:
        eng.sweep(Dw, al, tl, noise=nz); hist.append((eng.last or {}).get('E', eng.stats['energies'][-1]) if orth else eng.stats['energies'][-1])
    extra = 0
    while extra < 12:                                                  # closing sweeps until converged
        tab = e3r.cap_table(eng)[-1]
        if tab['above_tolerance'] == 0 and abs(hist[-1]-hist[-2]) < 2e-7:
            break
        eng.sweep(D, 0.0, tol/30); hist.append(eng.last['E'] if orth else eng.stats['energies'][-1]); extra += 1
    tab = e3r.cap_table(eng)[-1]; E, nrm, res = st.energy(eng, 0)      # <psi|H|psi> from the product with H alone (no penalty)
    ov = {f: ex.state_overlap(eng, files[f]) for f in S['order']}; sz = st.layer_sz(eng)
    files[name] = os.path.join(out, name + '.npz'); st.save_state(eng, files[name], D=D, seed=seed, orthogonal_to=list(orth), weight=wt, script='two_states.py')
    S['states'][name] = dict(seed=seed, D=D, orthogonal_to=list(orth), E=E, last_change=hist[-1]-hist[-2], closing_sweeps_added=extra, solves_above_tolerance_last_sweep=tab['above_tolerance'],
                             largest_ratio_last_sweep=tab['largest_ratio'], centre_residual_H=res, overlaps=ov, layer_sz=sz, largest_bond=max(eng.bond_sizes()), seconds=time.perf_counter()-t0,
                             penalised=(eng.last or {}).get('E_penalised'),
                             # single-layer (local) residuals of the LAST sweep: the Lanczos estimate at the end of each layer solve, for the operator
                             # that solve minimises (H, or H + penalty for the orthogonal states); not a residual of the whole state
                             last_sweep_solves=[[e['layer'], e['n'], e['k'], e['residual'], e['tolerance']] for e in eng.reslog if e['sweep'] == eng.sweep_no],
                             largest_local_residual_last_sweep=max(e['residual'] for e in eng.reslog if e['sweep'] == eng.sweep_no))
    S['order'].append(name); json.dump(S, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    rings = sz[0::2]; mid = sz[1::2]
    print(f'{name:10s} seed {seed:2d} D {D}: E = {E:.8f}  (last change {hist[-1]-hist[-2]:+.1e}, +{extra} closing sweeps, {tab["above_tolerance"]} solves above tolerance)  {time.perf_counter()-t0:.0f} s')
    print(f'           single-layer residuals, last sweep: largest {S["states"][name]["largest_local_residual_last_sweep"]:.1e} (tolerance {tab["tolerance"]:.1e}); centre tensor against H alone {res:.1e}')
    if ov:
        print('           overlaps: ' + '  '.join(f'{k} {v:+.4f}' for k, v in ov.items()))
    print('           S_z per ring:  ' + ' '.join(f'{x:+.3f}' for x in rings)); print('           S_z per layer between: ' + ' '.join(f'{x:+.3f}' for x in mid), flush=True)
    del eng
    return E


print(f'{lat.name}, N = {lat.N}, nup = {nup}, K = {K}, D = {D}, weight {wt}')
print('1. candidates'); Ec = {f'cand{s}': run(f'cand{s}', s, D) for s in (0, 1, 2)}
A = min(Ec, key=Ec.get); S['A'] = A; print(f'2. A = {A} (E = {Ec[A]:.8f}); B = lowest state orthogonal to A')
Eb = {f'B{s}': run(f'B{s}', s, D, orth=(A,)) for s in (11, 12, 13)}; B = min(Eb, key=Eb.get); S['B'] = B
print(f'3. best B = {B} (E = {Eb[B]:.8f}, {Eb[B]-Ec[A]:+.6f} above A); the lowest state orthogonal to it')
for s in (21, 22):
    run(f'notB{s}', s, D, orth=(B,))
print('4. C = lowest state orthogonal to A and B'); run('C31', 31, D, orth=(A, B))
if D2:
    print(f'5. A and B at D = {D2}'); run(f'A_D{D2}', S['states'][A]['seed'], D2); run(f'B_D{D2}', S['states'][B]['seed'], D2, orth=(f'A_D{D2}',))
print('done')
