#!/usr/bin/env python3
"""Kagome gap stage 4, closing experiment: DMRG inside a window of layers of the cylinder, with every
tensor outside the window kept as it is in the start state.

    s4_window.py ENGINE_DIR Lx c D out.json start.npz wL wR [ladders=2] [close=12] [save=DIR] [name=...] [cls=gr|host]

The start state must have its centre inside the window [wL, wR] (layers, both included).  Typical starts: a spin flip
on a layer inside the window applied to a singlet (excite_state.py) -- then the layers left of the window are the
singlet's left-orthonormal tensors and the layers right of it the singlet's right-orthonormal tensors with every bond
label moved by the quantum numbers of the flip; the singlet itself with
its centre moved into the window (excite_state.py op=id) for the re-optimisation of the background in the same window;
or the result of a smaller window (the start then lies in the variational space of the larger window: the first
energy printed must equal the last of the smaller run).

What the frozen outside means.  The outside TENSORS are fixed, so each outside block (left of the window, right of
it) is confined to the span of the Schmidt states the start state keeps on its interface bond (D states); inside that
span the window tensors choose freely.  The outside is therefore not frozen in the singlet state: it can carry part of
the extra spin, as far as the singlet's kept Schmidt states with one spin more or less reach (in the 44-spin test more
than half of S_z sits outside a three-layer window).  The layer profile of the whole cylinder is the measurement of how
far the excitation leaks out.

The sweeps solve and move only inside the window: right from wL to wR-1, left from wR to wL+1, a last solve at wL.
The bonds wL and wR+1 (the two interfaces) are never moved, so their bases, sector sizes and the environments built
from the outside tensors stay fixed; the bonds inside the window are truncated to D with the usual sketched expansion.
`ladders` standard ladders (tolerance 3e-5 while expanding, 1e-6 without), then closing sweeps until no solve ends above
its tolerance and the energy moves by less than 1e-7 (at most `close`).  The energy is <H> of the whole cylinder.
ladders=0 close=0: no sweep at all, only the energy of the start state evaluated with the centre on wL (the check that a
state found in a smaller window lies in the larger window's space with the same energy).

Checks written to the output: a fingerprint (size, sum, sum of squares) of every tensor outside the window before and
after the run, and the sector sizes of the two interface bonds.  After the state is saved (centre on wL) the centre is
moved to layer 0 without truncation and profiles.py gives <S_z> of every layer and the energy of every row of bonds of
the whole cylinder.

cls=host runs the same on the CPU engine (small cylinders, tests)."""
import sys, os, json, time
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap'))
import numpy as np
import edc_dmrg as ed, edc_dmrg_state as st
from profiles import profiles
import s4lat

Lx, c, D = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = sys.argv[5]; args = sys.argv[6:]
files = [a for a in args if '=' not in a]; opt = dict(a.split('=', 1) for a in args if '=' in a); start = files[0]; wL, wR = int(files[1]), int(files[2])
ladders, close, save = int(opt.get('ladders', 2)), int(opt.get('close', 12)), opt.get('save'); host = opt.get('cls', 'gr') == 'host'
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N
if host:
    xp = np; cls = ed.DMRG
else:
    import cupy as cp, edc_dmrg_gpu3r as e3r, edc_dmrg_gpu3gr as e3gr
    xp = cp; cls = e3gr.DMRGGPU3gr
t0 = time.perf_counter(); eng = st.load_state(start, model, cls=cls); n = eng.n; c0 = eng.loaded['centre']; nup = int(eng.bond[n].m[0]); K = int(eng.bond[n].k[0])
assert 0 <= wL <= c0 <= wR <= n-1, f'the centre of the start ({c0}) must lie in the window [{wL}, {wR}]'
outside = [r for r in range(n) if r < wL or r > wR]


def fingerprint():
    return [(int(eng.M[r].size), float(xp.sum(eng.M[r])), float(xp.sum(eng.M[r]*eng.M[r]))) for r in outside]


def norm(r):
    return float(xp.sqrt(xp.sum(eng.M[r]*eng.M[r])))


def to_left(r):                                                        # centre from r to r-1, nothing truncated
    if not host:
        eng._dev = (r, None, eng.M[r]/norm(r))
    eng.move_left(r, 10**9, 0.0)


fp0 = fingerprint(); faces0 = (eng.bond[wL].dims.tolist(), eng.bond[wR+1].dims.tolist())
for r in range(c0, wL, -1):
    to_left(r)
if not host:
    eng._dev = None
eng.M[wL] = eng.M[wL]/norm(wL); E_start = st.energy(eng, wL)[0]; eng.oom = []; eng.reslog = []; eng.sweep_no = 0; log = []
print(f'{lat.name} D {D}: start {os.path.basename(start)} (S_z {nup-N//2}, K {K}), window layers {wL}-{wR} ({wR-wL+1} layers, {sum(len(lat.layers[r]) for r in range(wL, wR+1))} spins), '
      f'<H> = {E_start:.10f}; interface bonds {int(sum(faces0[0]))} and {int(sum(faces0[1]))}', flush=True)


def sweep(al):
    ts = time.perf_counter(); tol = 3e-5 if al > 0 else 1e-6; eng.sweep_no += 1; eng.sweep_D = D; eng.stats['truncation'] = 0.0; eng.peak = 0; E = None
    for r in range(wL, wR):
        E = eng.solve(r, tol); eng.move_right(r, D, al)
    for r in range(wR, wL, -1):
        E = eng.solve(r, tol); eng.move_left(r, D, al)
    E = float(eng.solve(wL, tol))
    log.append(dict(alpha=al, E=E, discarded=float(eng.stats['truncation']), largest_bond=int(max(b.dims.sum() for b in eng.bond[wL:wR+2])), seconds=time.perf_counter()-ts,
                    pool_gib=getattr(eng, 'peak', 0)/2**30, oom_retries=len(getattr(eng, 'oom', []))))
    print(f'  sweep {len(log):2d} (expansion {al:.0e}): <H> = {E:.10f}, discarded {log[-1]["discarded"]:.1e}, largest bond in the window {log[-1]["largest_bond"]}, {log[-1]["seconds"]:.0f} s', flush=True)
    if not host:
        cp.get_default_memory_pool().free_all_blocks()
    return E


def above():
    return 0 if host else e3r.cap_table(eng)[-1]['above_tolerance']


E = E_start
for _ in range(ladders):
    for al in ed.ALPHAS:
        E = sweep(al)
nclose = 0; Eold = None
while nclose < close:
    if nclose and above() == 0 and abs(E-Eold) < 1e-7:
        break
    Eold = E; E = sweep(0.0); nclose += 1
t1 = time.perf_counter(); fp1 = fingerprint(); faces1 = (eng.bond[wL].dims.tolist(), eng.bond[wR+1].dims.tolist())
drift = max([max(abs(a[1]-b[1]), abs(a[2]-b[2])) for a, b in zip(fp0, fp1)] + [0.0]); same = all(a[0] == b[0] for a, b in zip(fp0, fp1)) and faces0 == faces1
name = opt.get('name', os.path.basename(out)[:-5]); path = None
if save:
    os.makedirs(save, exist_ok=True); path = os.path.join(save, name + '.npz')
    st.save_state(eng, path, D=D, start=os.path.basename(start), window=[wL, wR], job=os.environ.get('SLURM_JOB_ID', ''), energy=float(E), script='s4_window.py')
tab = None if host else e3r.cap_table(eng); reslog = None if host else eng.reslog
for r in range(wL, 0, -1):                                              # the profiles need the centre on layer 0
    to_left(r)
if not host:
    eng._dev = None
eng.M[0] = eng.M[0]/norm(0); pr = profiles(eng, D, nup, E); z = np.array(pr['layer_sz']); sizes = [len(y) for y in lat.layers]
res = dict(lattice=lat.name, N=N, Lx=Lx, c=c, D=D, window=[wL, wR], start=start, engine=open(os.path.join(V, 'FROZEN_AT')).read().strip() if os.path.exists(os.path.join(V, 'FROZEN_AT')) else V,
           runs=[dict(name=name, Sz=nup-N//2, K=K, E=float(E), E_start=float(E_start), closing_sweeps=nclose, sweeps=log, solves=tab, reslog=reslog, oom=getattr(eng, 'oom', []), state_file=path, seconds=t1-t0,
                      outside_unchanged=bool(same), outside_drift=float(drift), interface_bonds=[int(sum(faces1[0])), int(sum(faces1[1]))], layer_sizes=sizes, **pr)])
json.dump(res, open(out, 'w'), indent=1)
print(f'{lat.name} D {D} {name}: window {wL}-{wR}, <H> = {E:.10f} (start {E_start:.10f}), {t1-t0:.0f} s, closings {nclose}'
      + (f', last change {log[-1]["E"]-(log[-2]["E"] if len(log) > 1 else E_start):+.1e}' if log else ', no sweep (the start state evaluated in this window)')
      + ('' if host or not tab else f', last sweep {tab[-1]["above_tolerance"]} of {tab[-1]["solves"]} solves above tolerance') + f'; tensors outside the window unchanged: {same} (largest drift of a sum {drift:.1e})\n'
      f'   S_z per layer: ' + ' '.join(f'{x:+.3f}' for x in z) + f'\n   S_z inside the window {z[wL:wR+1].sum():+.4f}, outside {z.sum()-z[wL:wR+1].sum():+.4f}; rows sum - <H> {pr["row_sum_minus_E"]:+.1e}', flush=True)
print('done')
