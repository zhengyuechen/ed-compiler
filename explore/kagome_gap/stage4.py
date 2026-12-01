#!/usr/bin/env python3
"""Kagome gap, stage 4 (2026-11-24): runs of the YC cylinders with ring ends on a frozen GPU engine, by default (from
2026-11-25) cls=1slab = v3gr2 with S^L and S^R of a Product in one block (H100: pool peak 78.5 -> 68.9 GiB,
Krylov fallbacks 17 -> 0, sweep energies within 2.7e-8 J of v3gr2); cls=gr keeps the earlier default (v3g products + the
record of every layer solve + the memory pool freed after every sweep) for reproducing earlier jobs.

    stage4.py ENGINE_DIR cont Lx c D out.json file.npz [file.npz ...] [ladders=1] [close=12] [save=DIR] [cls=1slab|gr|r] [fixed=n] [end=x] [endL=x] [rehash=1]
    stage4.py ENGINE_DIR new  Lx c D out.json sz=1 K=1 start=random|A|B|C|E seed=0 [ladders=2] [close=12] [end=x] [endL=x] [save=DIR]

cont   each saved state is read back (centre on layer 0) and swept at D: `ladders` times the standard expansion ladder
       (edc_dmrg.ALPHAS; tolerance 3e-5 while expanding, 1e-6 without), then closing sweeps (no expansion, 1e-6) until
       no solve ends above its tolerance at the Krylov cap and the energy moves by less than 1e-7, at most `close`.
       fixed=n: exactly n closing sweeps, no stopping rule (for comparing two engines sweep by sweep).
new    a new state: random start (two warm-up sweeps with noise at D/4 and D/2, as edc_dmrg_gpu.run) or patterned start
       A / B (kg_run2.py: four sweeps at max(64, D/4) on a Hamiltonian whose rows next to even (A) or odd (B) rings are
       30 % stronger), then `ladders` ladders and the closing sweeps as above.  Start C: the warm-up Hamiltonian has its
       rows of bonds growing linearly from 1 at the central ring to 1.3 at the end rings, which puts an excitation in
       the middle of the cylinder (single-site sweeps move a triplet along the cylinder only slowly: at 128 spins the
       patterned starts A, B stayed in the left third, a test run).  Start E is the opposite: rows falling linearly from
       1.3 at the central ring to 1 at the end rings, which pushes the magnetisation towards both ends (at 104 spins the
       lowest K = 1 state has its two lumps of magnetisation on the second 4-spin layer from each end).
end=x  the bonds inside the two end rings and between each end ring and its neighbouring layer get 1 + x (both ends:
       the end exchange symmetry of the cylinder is kept).  The states are saved with the lattice hash of the changed
       model, so they can only be read back with the same x.
endL=x the left end block only (ring 0 and its row of bonds to layer 1, B_L of s4lat.py) gets an extra x: the end exchange
       is then no symmetry of H.  rehash=1 (cont): read states saved for other end couplings (same cylinder, same labels;
       the tensors are a valid start for any couplings) -- for following a saved state into a changed Hamiltonian.
       A file whose centre is not on layer 0 (a mirror image of edc_dmrg_mirror has it on the last layer) is brought there
       first, without truncation.  For these two cases the overlap with the source is taken with a copy of the tensors
       made right after reading (kept in host memory).

Per state (out.json, rewritten after every state): energy per sweep, discarded weight per sweep (the sum over the
moves of one sweep), seconds, pool size, the solve record per sweep (edc_dmrg_gpu3r.cap_table), the final energy and the
discarded weight of the last sweep, <S_z> per layer, the energy of every row of bonds (profiles.py), overlap with the
state it started from (cont), and the saved file."""
import sys, os, json, time
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, edc_dmrg as ed
from profiles import profiles
import s4lat

mode = sys.argv[2]; Lx, c, D = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); out = sys.argv[6]
args = sys.argv[7:]; files = [a for a in args if '=' not in a]; opt = dict(a.split('=', 1) for a in args if '=' in a)
ladders = int(opt.get('ladders', 1 if mode == 'cont' else 2)); close = int(opt.get('close', 12)); fixed = opt.get('fixed'); save = opt.get('save')
end, endL = float(opt.get('end', 0.0)), float(opt.get('endL', 0.0)); lattice = s4lat.lattice; ends = s4lat.end_rows(Lx, end, endL)


lat = lattice(Lx, c, ends); model = ed.Model(lat); N = lat.N
if not end and not endL:
    assert sorted(lat.global_bonds()) == sorted(ed.kagome_cylinder(Lx, c).global_bonds())
import cupy as cp, edc_dmrg_gpu as eg, edc_dmrg_gpu3r as e3r, edc_dmrg_state as st, edc_dmrg_excited as ex
if opt.get('cls', '1slab') == 'gr':
    import edc_dmrg_gpu3gr as e3gr
    cls = e3gr.DMRGGPU3gr
elif opt.get('cls', '1slab') == '1slab':                                                # v3gr2 with S^L and S^R of a Product in one block
    import edc_dmrg_gpu3g1slab as e31s
    cls = e31s.DMRGGPU3g1slab
else:
    class cls(e3r.DMRGGPU3r):                                           # v3r with the same per-sweep log and pool release as v3gr
        version = 'gpu-v3r+log'

        def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
            if not hasattr(self, 'sweep_log'):
                self.sweep_log = []
            t0 = time.perf_counter(); E = super().sweep(Dmax, alpha, tol, noise); pool = cp.get_default_memory_pool()
            self.sweep_log.append(dict(D=int(Dmax), alpha=float(alpha), tol=float(tol), E=float(E), discarded=float(self.stats['truncation']),
                                       largest_bond=int(max(b.dims.sum() for b in self.bond)), seconds=time.perf_counter()-t0, pool_gib=pool.total_bytes()/2**30))
            pool.free_all_blocks()
            return E
frozen = open(os.path.join(V, 'FROZEN_AT')).read().strip() if os.path.exists(os.path.join(V, 'FROZEN_AT')) else V
pool = cp.get_default_memory_pool()


def load_any(f):
    """st.load_state without the lattice hash: a state of the same cylinder saved for other couplings."""
    z = np.load(f, allow_pickle=False); head = json.loads(str(z['head']))
    assert (head['N'], head['c'], head['mod'], head['layers']) == (N, lat.c, model.mod, [len(y) for y in lat.layers]), f'{f}: another cylinder'
    eng = cls(model, head['nup'], head['K'])
    for r in range(eng.n+1):
        assert np.array_equal(eng.bond[r].m, z[f'm{r}']) and np.array_equal(eng.bond[r].k, z[f'k{r}']), f'labels of bond {r} differ from the file'
    st.install(eng, [z[f'd{r}'] for r in range(eng.n+1)], [z[f'M{r}'] for r in range(eng.n)], head['centre']); eng.loaded = head
    eng.loaded['energy'] = st.energy(eng, head['centre'])[0]              # the energy of the saved state in the present Hamiltonian
    return eng


def recentre(eng, c0):
    """Move the centre from layer c0 to layer 0 without truncating (v3 moves; with no expansion a move to the left needs
    only the normalised centre tensor on the device)."""
    for r in range(c0, 0, -1):
        x = eng.M[r]/cp.linalg.norm(eng.M[r]); eng._dev = (r, None, x); eng.move_left(r, 10**9, 0.0)
    eng._dev = None; eng.M[0] = eng.M[0]/cp.linalg.norm(eng.M[0])


def overlap_stored(eng, s):
    """<s|state of eng> for a Stored copy s (edc_dmrg_excited.state_overlap for a file)."""
    for r in range(eng.n-1, 0, -1):
        s.grow_right(eng, r, eng.M[r])
    v = eng.M[0]
    return float(s.phi(eng, 0) @ v)/float((v @ v)**0.5)


def finish(eng, E):
    """Ladders, then closing sweeps; returns the energy and the number of closing sweeps."""
    for _ in range(ladders):
        for al in ed.ALPHAS:
            E = eng.sweep(D, al, 3e-5 if al > 0 else 1e-6)
    nclose = 0; Eold = None
    while nclose < (int(fixed) if fixed else close):
        if not fixed and nclose and e3r.cap_table(eng)[-1]['above_tolerance'] == 0 and abs(E-Eold) < 1e-7:
            break
        Eold = E; E = eng.sweep(D, 0.0, 1e-6); nclose += 1
    return E, nclose


def patterned(nup, K, seed, pattern):
    sgn = 1.0 if pattern == 'A' else -1.0; mid = (Lx-1)/2.0
    pos = lambda kind, ring: ring + (0.5 if kind == 'out' else -0.5 if kind == 'in' else 0.0)      # where the row sits along the cylinder
    shape = ((lambda kind, ring: 1.0 + 0.3*abs(pos(kind, ring)-mid)/mid) if pattern == 'C' else (lambda kind, ring: 1.3 - 0.3*abs(pos(kind, ring)-mid)/mid) if pattern == 'E'
             else (lambda kind, ring: 1.0 + 0.3*sgn*(1 if ring % 2 == 0 else -1)))
    pat = ed.Model(lattice(Lx, c, lambda kind, ring: ends(kind, ring)*shape(kind, ring)))
    Dw = max(64, D//4); _, src, _ = eg.run(pat, Dw, nup=nup, K=K, cls=cls, sweeps=4, seed=seed, log=None)
    eng = cls(model, nup, K, seed=seed)
    for r in range(eng.n+1):
        eng.bond[r].dims[:] = src.bond[r].dims
    for r in range(eng.n):
        eng.plan[r] = ed.Plan(model, r, eng.bond[r], eng.bond[r+1]); eng.M[r] = src.M[r].copy()
    for r in range(eng.n-1, 0, -1):
        eng._grow_right(r)
    del src
    return eng


def record(eng, E, nclose, t0, extra):
    t1 = time.perf_counter(); path = None
    if save:
        path = os.path.join(save, os.path.basename(out)[:-5] + f'_{extra["name"]}.npz')
        st.save_state(eng, path, D=D, end=end, endL=endL, job=os.environ.get('SLURM_JOB_ID', ''), energy=float(E), schedule=f'{ladders} ladders + closings', engine_dir=frozen,
                      **{k: v for k, v in extra.items() if k not in ('name', 'source_stored')})
    src = extra.pop('source_stored', None)
    ov = overlap_stored(eng, src) if src is not None else (ex.state_overlap(eng, extra['source']) if extra.get('source') else None)
    del src
    nup = int(eng.bond[eng.n].m[0]); pr = profiles(eng, D, nup, E); t2 = time.perf_counter()
    last0 = [s for s in eng.sweep_log if s['alpha'] == 0.0][-1]; sizes = [len(y) for y in lat.layers]
    w56 = s4lat.window(sizes, pr['layer_sz'], 56); w64 = s4lat.window(sizes, pr['layer_sz'], 64)
    r = dict(extra, E=float(E), closing_sweeps=nclose, discarded_last=last0['discarded'], seconds=t1-t0, profile_seconds=t2-t1, state_file=path, overlap_with_source=ov,
             sweeps=eng.sweep_log, solves=e3r.cap_table(eng), reslog=eng.reslog, oom=getattr(eng, 'oom', []), layer_sizes=sizes, central56=w56, central64=w64, **pr)
    tab = r['solves'][-1]; z = np.array(pr['layer_sz'])
    print(f'{lat.name} end {end:+g} endL {endL:+g} D {D} {extra["name"]}: E = {E:.10f}, {t1-t0:.0f} s, pool peak {max(s["pool_gib"] for s in eng.sweep_log):.1f} GiB, memory retries {len(getattr(eng, "oom", []))}, closings {nclose}, '
          f'last sweep {tab["above_tolerance"]} of {tab["solves"]} solves above tolerance (largest ratio {tab["largest_ratio"]:.1f}), last change {eng.sweep_log[-1]["E"]-eng.sweep_log[-2]["E"]:+.1e}'
          + (f', overlap with source {ov:+.5f}' if ov is not None else '') + f', rows sum - E {pr["row_sum_minus_E"]:+.1e}\n   S_z of the central {w56[1]} spins {w56[0]:+.4f} (uniform {z.sum()*w56[1]/N:.4f}), central {w64[1]} spins {w64[0]:+.4f} (uniform {z.sum()*w64[1]/N:.4f})\n   S_z per layer: ' + ' '.join(f'{x:+.3f}' for x in z)
          + '\n   ring rows: ' + ' '.join(f'{q["E"]:+.4f}' for q in pr['rows'] if q['kind'] == 'ring'), flush=True)
    return r


res = dict(mode=mode, lattice=lat.name, N=N, Lx=Lx, c=c, D=D, end=end, endL=endL, engine=frozen, cls=cls.version, ladders=ladders, close=close, fixed=fixed, runs=[])
if save:
    os.makedirs(save, exist_ok=True)
if mode == 'cont':
    for f in files:
        t0 = time.perf_counter(); eng = load_any(f) if opt.get('rehash') else st.load_state(f, model, cls=cls); c0 = eng.loaded['centre']; src = None
        if c0 != 0:
            recentre(eng, c0)
        if c0 != 0 or opt.get('rehash'):                                # the file cannot be read back as it is: keep a copy of the start
            eng.loaded['energy'] = st.energy(eng, 0)[0]; src = ex.Stored(eng, eng, 0.0, cp, host=True)
        E0 = eng.loaded['energy']; E, nclose = finish(eng, E0)
        res['runs'].append(record(eng, E, nclose, t0, dict(name=os.path.basename(f)[:-4], source=f, source_stored=src, source_centre=c0, E_source=E0, Sz=int(eng.bond[eng.n].m[0])-N//2, K=int(eng.bond[eng.n].k[0]))))
        json.dump(res, open(out, 'w'), indent=1); del eng; pool.free_all_blocks()
elif mode == 'new':
    sz, K, start, seed = int(opt.get('sz', 1)), int(opt.get('K', 0)), opt.get('start', 'random'), int(opt.get('seed', 0)); nup = N//2 + sz; t0 = time.perf_counter()
    if start == 'random':
        E, eng, _ = eg.run(model, D, nup=nup, K=K, cls=cls, seed=seed, log=None); lad = ladders - 1
    else:
        eng = patterned(nup, K, seed, start); E = None; lad = ladders
    ladders_saved = ladders; ladders = lad; E, nclose = finish(eng, E); ladders = ladders_saved
    res['runs'].append(record(eng, E, nclose, t0, dict(name=f'Sz{sz}_K{K}_{start}{seed}', Sz=sz, K=K, start=start, seed=seed)))
    json.dump(res, open(out, 'w'), indent=1)
print('done')
