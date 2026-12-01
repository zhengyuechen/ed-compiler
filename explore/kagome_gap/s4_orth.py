#!/usr/bin/env python3
"""Kagome gap stage 4: continue a saved state while staying orthogonal to other saved states of the same sector
(branch tracking 104 -> 128 spins).

    s4_orth.py ENGINE_DIR Lx c D out.json start.npz base1.npz [base2.npz ...] [ladders=2] [close=12] [weight=4] [maxit=24] [save=DIR] [name=...] [show=7,12]

weights=w1,w2,...: one weight per base state instead of the common `weight` (0 = only watched).  A NEGATIVE weight makes the
base state an attractor: the lowest state of H - |w| |base><base| (used with the base = a spin flip in the middle of the
cylinder applied to the singlet: the search is pulled to the levels that respond to that flip).

weight=0: no penalty at all (the product gets + 0 * phi): a free continuation that only watches the overlaps with the
base states after every sweep (branch tracking: does the lengthened 104-spin state go back to the known 128-spin one?).

After every sweep: <H>, the overlaps, <S_z> of every layer and the energy of
every row of bonds, taken during the sweep itself: at the first solve of each layer in a sweep (layers 0 ... n-1 in
order: the pass to the right, then the first solve of the pass back) the centre tensor gives the number of up spins to
its left and, with the environments, <H(layers left of it)> and <H(layers right of it)> -- the quantities of
profiles.py without moving the centre again.  Each layer is read at its own moment of the sweep, so in an expanding
sweep the rows are a snapshot in motion (their sum minus <H> is recorded); in closing sweeps they agree with
profiles.py.  show=a,b prints the rows touching layers a ... b after every sweep (the neighbourhood of the cut).

The start state is read back (its centre is moved to layer 0 if needed), the penalty terms w |base><base| of
edc_dmrg_excited are added, and the state is swept at D: `ladders` standard ladders (tolerance 3e-5 while expanding, 1e-6
without), then closing sweeps until no solve ends above its tolerance and <H> moves by less than 1e-7 (at most `close`).
The start may overlap the base states: the penalty removes that part during the first sweeps.

Engine: v3r with the grouped products of v3g, the memory pool freed before every solve and move, the smaller Krylov
reserve on out-of-memory (as edc_dmrg_gpu3gr), and the penalty of edc_dmrg_excited.excited INSIDE that wrapper:
excited(DMRGGPU3gr) would lose the penalty, because the v3gr2 solve replaces edc_dmrg_gpu.Product after the penalised
product has been set.  Here the order is  wrapper (ProductG, pool)  ->  excited (penalised ProductG)  ->  v3r solve.
The stored states stay in host memory (host_stored), one layer at a time on the device.

Output (out.json): per sweep <H> (without the penalty), the penalised value, the overlaps with the base states; at the
end <H>, the overlaps with every base state and with the start, the solve record, <S_z> per layer with the central
windows, the energy of every row of bonds; the state is saved to DIR."""
import sys, os, json, time
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap'))
import numpy as np, cupy as cp
import edc_dmrg as ed, edc_dmrg_gpu as eg, edc_dmrg_gpu3g as e3g, edc_dmrg_gpu3r as e3r, edc_dmrg_state as st, edc_dmrg_excited as ex
from profiles import profiles
import s4lat

Lx, c, D = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = sys.argv[5]; args = sys.argv[6:]
files = [a for a in args if '=' not in a]; opt = dict(a.split('=', 1) for a in args if '=' in a); start, base = files[0], files[1:]
ladders, close, wt, maxit, save = int(opt.get('ladders', 2)), int(opt.get('close', 12)), float(opt.get('weight', 4.0)), int(opt.get('maxit', 24)), opt.get('save')
show = [int(v) for v in opt['show'].split(',')] if 'show' in opt else None
wts = [float(v) for v in opt['weights'].split(',')] if 'weights' in opt else [wt]*len(base); assert len(wts) == len(base), 'weights=: one number per base state'
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; pool = cp.get_default_memory_pool()
Base = ex.excited(e3r.DMRGGPU3r, maxit=maxit, host_stored=True)


class Orth(Base):
    version = 'gpu-v3gr2+orth'; fallback = (24, 16)

    def solve(self, r, tol=1e-6, maxit=None):
        first = maxit or self.maxit; caps = [first] + [k for k in self.fallback if k < first]
        saved = eg.Product; eg.Product = e3g.ProductG                      # the penalised product of excited() subclasses what it finds here
        try:
            for i, cap in enumerate(caps):
                pool.free_all_blocks()
                try:
                    E = super().solve(r, tol, cap); self._track(r)
                    return E
                except cp.cuda.memory.OutOfMemoryError:
                    if i == len(caps)-1:
                        raise
                    self.oom.append(dict(sweep=getattr(self, 'sweep_no', 0), layer=int(r), reserve=int(cap)))
        finally:
            eg.Product = saved

    def _track(self, r):
        """Up spins left of layer r, <H(layers < r)> and <H(layers > r)> from the centre tensor just solved (profiles.py on the device)."""
        t = getattr(self, 'track', None)
        if t is None or r in t['seen']:
            return
        rr, H, x = self._dev; p = self.plan[r]; b = self.bond[r]; ml = 0.0; el = 0.0; er = 0.0; LH = self.LH[r]
        for i in range(p.nL):
            Di, Ci = int(p.DL[i]), int(p.C[i])
            if not Di or not Ci:
                continue
            Mi = x[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, Ci); ml += float(b.m[i])*float(cp.sum(Mi*Mi))
            if r > 0:
                el += float(cp.sum(Mi*(LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di) @ Mi)))
        if r < self.n-1:
            U = H.to_u(x); RH = self.RH[r+1]
            for j in range(p.nR):
                Rj, Dj = int(p.R[j]), int(p.DR[j])
                if Rj and Dj:
                    Uj = U[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(Rj, Dj); er += float(cp.sum(Uj*(Uj @ RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj))))
            del U
        t['mleft'][r] = ml; t['left'][r] = el; t['right'][r] = er; t['seen'].add(r)

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        pool.free_all_blocks(); return super().move_right(r, Dmax, alpha, cutoff)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        pool.free_all_blocks(); return super().move_left(r, Dmax, alpha, cutoff)


def recentre(eng, c0):
    for r in range(c0, 0, -1):
        x = eng.M[r]/cp.linalg.norm(eng.M[r]); eng._dev = (r, None, x); eng.move_left(r, 10**9, 0.0)
    eng._dev = None; eng.M[0] = eng.M[0]/cp.linalg.norm(eng.M[0])


t0 = time.perf_counter(); eng = st.load_state(start, model, cls=Orth); eng.oom = []; c0 = eng.loaded['centre']
if c0 != 0:
    recentre(eng, c0)
E_start = st.energy(eng, 0)[0]; src = ex.Stored(eng, eng, 0.0, cp, host=True)
for f, w in zip(base, wts):
    eng.orthogonal_to(f, w)
ov0 = eng.overlaps(0); names = [os.path.basename(f)[:-4] for f in base]
print(f'{lat.name} D {D}: start {os.path.basename(start)}, <H> = {E_start:.10f}; orthogonal to ' + ', '.join(names) + f' (weights {" ".join(f"{w:g}" for w in wts)}); overlaps of the start with them: ' + ' '.join(f'{o:+.4f}' for o in ov0), flush=True)
log = []; sizes = np.array([len(y) for y in lat.layers]); nupT = int(eng.bond[eng.n].m[0])


def rows_of(left, right, mleft, E):
    """Layer S_z and the energy of every row of bonds from the tracked quantities (the second half of profiles.profiles)."""
    n = eng.n; sz = np.diff(list(mleft) + [float(nupT)]) - sizes/2.0; e = np.diff(left); f = -np.diff(right); rows = []; mis = 0.0
    for r in range(0, n, 2):
        ein = f[r-2] if r >= 2 else None; eout = e[r+1] if r+1 <= n-2 else None
        a = (e[r] - (ein or 0.0)) if r <= n-2 else None; c_ = (f[r-1] - (eout or 0.0)) if r >= 1 else None
        if a is not None and c_ is not None:
            mis = max(mis, abs(a-c_))
        ring = a if c_ is None else c_ if a is None else 0.5*(a+c_)
        if ein is not None:
            rows.append(dict(kind='in', ring=r//2, x=r-0.5, E=float(ein)))
        rows.append(dict(kind='ring', ring=r//2, x=float(r), E=float(ring)))
        if eout is not None:
            rows.append(dict(kind='out', ring=r//2, x=r+0.5, E=float(eout)))
    return [float(v) for v in sz], rows, float(mis), float(sum(q['E'] for q in rows) - E)


def sweep(al):
    ts = time.perf_counter(); eng.peak = 0; n = eng.n; eng.track = dict(seen=set(), mleft=[0.0]*n, left=[0.0]*n, right=[0.0]*n)
    Ep = eng.sweep(D, al, 3e-5 if al > 0 else 1e-6); E = eng.last['E']; t = eng.track; eng.track = None
    sz, rows, mis, rs = rows_of(t['left'], t['right'], t['mleft'], E) if len(t['seen']) == n else (None, None, None, None)
    log.append(dict(alpha=al, E=E, E_penalised=Ep, overlaps=eng.last['overlaps'], largest_bond=int(max(b.dims.sum() for b in eng.bond)), seconds=time.perf_counter()-ts, pool_gib=eng.peak/2**30, oom_retries=len(eng.oom),
                    layer_sz=sz, rows=rows, ring_mismatch=mis, row_sum_minus_E=rs))
    print(f'  sweep {len(log):2d} (expansion {al:.0e}): <H> = {E:.10f}' + (f', with penalty {Ep:.10f}' if any(wts) else '') + ', overlaps ' + ' '.join(f'{o:+.4f}' for o in eng.last['overlaps'])
          + f', {log[-1]["seconds"]:.0f} s, pool {log[-1]["pool_gib"]:.1f} GiB, memory retries {len(eng.oom)}, rows sum - <H> {rs:+.1e}', flush=True)
    print('       S_z per layer: ' + ' '.join(f'{v:+.3f}' for v in sz), flush=True)
    if show:
        print(f'       rows at layers {show[0]}-{show[1]}: ' + ' '.join(f'{q["kind"][0]}{q["ring"]} {q["E"]:+.4f}' for q in rows if show[0]-0.5 <= q['x'] <= show[1]+0.5), flush=True)
    pool.free_all_blocks()
    return E


for _ in range(ladders):
    for al in ed.ALPHAS:
        E = sweep(al)
nclose = 0; Eold = None
while nclose < close:
    if nclose and e3r.cap_table(eng, maxit)[-1]['above_tolerance'] == 0 and abs(E-Eold) < 1e-7:
        break
    Eold = E; E = sweep(0.0); nclose += 1
t1 = time.perf_counter(); E = st.energy(eng, 0)[0]; ovb = {n: ex.state_overlap(eng, f) for n, f in zip(names, base)}
for r in range(eng.n-1, 0, -1):                                           # overlap with the start (a host copy made after reading)
    src.grow_right(eng, r, eng.M[r])
ovs = float(src.phi(eng, 0) @ eng.M[0])/float((eng.M[0] @ eng.M[0])**0.5); del src
name = opt.get('name', os.path.basename(out)[:-5]); path = None
if save:
    os.makedirs(save, exist_ok=True); path = os.path.join(save, name + '.npz')
    st.save_state(eng, path, D=D, start=os.path.basename(start), orthogonal_to=names, weight=wt, weights=wts, job=os.environ.get('SLURM_JOB_ID', ''), energy=float(E), script='s4_orth.py')
tab = e3r.cap_table(eng, maxit); last = [e for e in eng.reslog if e['sweep'] == eng.sweep_no]; nup = int(eng.bond[eng.n].m[0])
eng.prev = []                                                             # profiles() moves the centre: no penalty terms needed any more
pr = profiles(eng, D, nup, E); z = np.array(pr['layer_sz']); sizes = [len(y) for y in lat.layers]
if log[-1]['layer_sz'] is not None:
    print(f'   last sweep record against profiles.py: layer S_z {np.abs(np.array(log[-1]["layer_sz"]) - z).max():.1e}, rows {max(abs(a["E"]-b["E"]) for a, b in zip(log[-1]["rows"], pr["rows"])):.1e}', flush=True)
w56 = s4lat.window(sizes, pr['layer_sz'], 56); w64 = s4lat.window(sizes, pr['layer_sz'], 64)
res = dict(lattice=lat.name, N=N, Lx=Lx, c=c, D=D, engine=open(os.path.join(V, 'FROZEN_AT')).read().strip() if os.path.exists(os.path.join(V, 'FROZEN_AT')) else V, cls=Orth.version, start=start, base=base,
           weight=wt, weights=wts, maxit=maxit, ladders=ladders, runs=[dict(name=name, Sz=nup-N//2, K=int(eng.bond[eng.n].k[0]), E=float(E), E_start=E_start, overlaps_start_with_base=ov0, overlaps_with_base=ovb,
                                                              overlap_with_start=ovs, closing_sweeps=nclose, sweeps=log, solves=tab, reslog=eng.reslog, oom=eng.oom, state_file=path, seconds=t1-t0,
                                                              layer_sizes=sizes, central56=w56, central64=w64, **pr)])
json.dump(res, open(out, 'w'), indent=1)
print(f'{lat.name} D {D} {name}: <H> = {E:.10f}, {t1-t0:.0f} s, memory retries {len(eng.oom)}, closings {nclose}, last sweep {tab[-1]["above_tolerance"]} of {tab[-1]["solves"]} solves above tolerance '
      f'(largest residual / tolerance {max(e["residual"]/e["tolerance"] for e in last):.2f}), last change {log[-1]["E"]-log[-2]["E"]:+.1e}\n   overlaps with the base states: '
      + '  '.join(f'{k} {v:+.5f}' for k, v in ovb.items()) + f';  with the start {ovs:+.5f}\n   S_z of the central {w56[1]} spins {w56[0]:+.4f}, central {w64[1]} spins {w64[0]:+.4f}\n   S_z per layer: '
      + ' '.join(f'{x:+.3f}' for x in z) + '\n   ring rows: ' + ' '.join(f'{q["E"]:+.4f}' for q in pr['rows'] if q['kind'] == 'ring'), flush=True)
print('done')
