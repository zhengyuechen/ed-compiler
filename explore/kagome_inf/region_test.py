#!/usr/bin/env python3
"""Excitation-region test on a saved infinite YC state: the same background, B on one layer of the engine
(ring of 2c spins or the c spins between rings) against B on a merged pair (ring + following c spins, 3c spins).
The merged ansatz holds the single-layer one, so its levels are lower or equal; how much lower measures how much the
one-layer region misses.

    region_test.py ENGINE_DIR state.pkl OUT.json [cases=1:0:0,1:0:1,...] [nev=2] [tol=1e-7] [maxit=900 per level] [budget=8 GB of Lanczos vectors] [residuals=estimate|true] [level_tol=1e-10] [memhook=1: peaks of the bytes in use (background, excitation construction, whole case)]
                  [hostbg=1: the excitation copies the background straight from the host (one device copy during construction)]
                  [slab=GB: slab stacks built and used in label ranges of at most this size (with hostbg=1; real momenta)]
                  [fold=2: the cell doubled (hostbg=1): p = pi per supercell holds the cell momenta pi/2, 3 pi/2 in real arithmetic]
                  [dedup=0|1: B-environment terms reused within one product (default 1)]
                  [replay=joint|separate (default joint)] [replay_host=1|0 (default 1): joint sums on the host, overlapped with products]

cases: S_z : K : p/pi.  The state file is what yc_uniform_gpu.py save= writes (dims, AC, AL, AR, C, c)."""
import sys, os, time, json, pickle, gc
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import edc.umps.block as ub
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); nev = int(kw.get('nev', 2)); tol = float(kw.get('tol', 1e-7)); maxit = int(kw.get('maxit', 900)); budget = float(kw.get('budget', 8)); rmode = kw.get('residuals', 'estimate'); ltol = float(kw.get('level_tol', 1e-10)); memhook = kw.get('memhook', '0') == '1'
slab = float(kw['slab']) if kw.get('slab') else None   # GB: slab stacks in label ranges (edc.umps.slab): merged environments and the excitation
hostbg = kw.get('hostbg', '0') == '1'
xopt = {} if kw.get('dedup') is None else {'dedup': kw['dedup'] == '1'}   # dedup=0: the B-environment passes without reuse (checks against older runs)
replay = kw.get('replay', 'joint'); replay_host = kw.get('replay_host', '1') == '1'
fold = int(kw.get('fold', 1))                   # unit cell repeated fold times (hostbg=1): p is per supercell; fold = 2, p = pi holds the cell momenta pi/2 and 3 pi/2 (real arithmetic)           # the excitation copies the background from the host: one copy on the card, not two (D = 1238 merged ran out of memory with two)
cases =[tuple(float(x) for x in s.split(':')) for s in kw.get('cases', '1:0:0,1:0:1,1:1:0,1:2:1,0:2:1').split(',')]
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; out = sys.argv[3]
theta = float(kw.get('theta', st.get('theta_over_pi', 0.0)))   # spin flux in units of pi (twist_inf.py states carry it): one-layer and merged models both twisted
if theta:
    import edc.dmrg.twist as tw
    Mdl = lambda lat: tw.TwistModel(lat, theta*np.pi)
else:
    Mdl = ed.Model
if 2*c > 10:                                                       # rings of more than 10 spins (YC12): the dense layer basis up to 12 spins before the one-layer model
    big_layers.enable(ed, 12)
m5 = Mdl(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims'], batched=False).from_host(u); g.environments(tol=1e-12)
D = max(int(b.dims.sum()) for b in g.bond[:4]); nspin = 6*c; e1 = g.e; bd = [int(b.dims.sum()) for b in g.bond[:4]]; g.release(); del g   # off the card before the merged environments
print(f'YC{2*c} state {sys.argv[2]}: bond dimensions {bd}, energy per spin {e1/nspin:.9f}', flush=True)
t0 = time.perf_counter(); big_layers.enable(ed, 12)
if kw.get('sparse'):                                                # layers of sparse=N ... 20 spins built sparse (edc.dmrg.sparse_layers): YC12 merged pairs (18 spins)
    import edc.dmrg.sparse_layers as esl; esl.enable(ed, int(kw['sparse']), 20)
mB = Mdl(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); tm = time.perf_counter()-t0
t0 = time.perf_counter(); uB = ub.block_uniform(u, cellB); iso, ac = ub.gauge_errors(uB); tb = time.perf_counter()-t0
geoB = ug.Geometry(mB, 2, r0=2); gB = ug.UniformGPU(geoB, uB.dims, batched=False).from_host(uB)
if slab:
    gB.slab_cap = int(slab*2**30/8)
gB.environments(tol=1e-12)
res = dict(state=sys.argv[2], c=c, theta_over_pi=theta, D=D, bond_dimensions=bd, E_per_spin=e1/nspin, E_per_spin_merged=gB.e/nspin,
           merged_isometry_error=iso, merged_gauge_error=ac, seconds_model=tm, seconds_merge=tb, cases=[])
print(f'merged model {tm:.0f} s, merged state {tb:.0f} s (|A_L^T A_L - 1| {iso:.1e}, |A_L C - A_C| {ac:.1e}); energy per spin merged {gB.e/nspin:.12f}, '
      f'original {e1/nspin:.12f}, difference {abs(e1-gB.e)/nspin:.1e}', flush=True)
gB.release()                                              # both states are rebuilt per case from the host copies u, uB and released once the
                                                                       # excitation holds its own copy (D = 1238: the one-layer state left on the card made the merged environments run out of memory)
class PeakHook(cp.cuda.MemoryHook):
    """High-water mark of the bytes in use in the cupy pool (arrays alive), updated on every allocation (memhook=1)."""
    name = 'peak'

    def __init__(self):
        self.pool = cp.get_default_memory_pool(); self.peak = 0

    def malloc_postprocess(self, **kw):
        self.peak = max(self.peak, self.pool.used_bytes())

    def reset(self):
        self.peak = self.pool.used_bytes()


class HostBackground:
    """What ExcitationGPU reads from its background (geo, dims, plans, A_C, A_L, A_R, C as blocks), served from the host
    copy (umps.Uniform).  ExcitationGPU builds its own device copy on the common label lists anyway; with this the card
    does not also hold the caller's copy during that construction (hostbg=1)."""
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


hook = PeakHook() if memhook else None
if hostbg:
    if fold == 1:
        hb1 = HostBackground(ug.Geometry(m5, 4, r0=4), u); hbB = HostBackground(geoB, uB)
    else:                                                              # the same state on a cell of fold copies (tensors repeated layer by layer)
        class _Rep:
            def __init__(self, x, k):
                self.dims = list(x.dims)*k; self.AC = list(x.AC)*k; self.AL = list(x.AL)*k; self.AR = list(x.AR)*k; self.C = list(x.C)*k
        mF = Mdl(ed.kagome_cylinder(2*fold + 3, c)); mBF = Mdl(ub.block_lattice(ed, ed.kagome_cylinder(2*fold + 4, c, tail=True)))
        hb1 = HostBackground(ug.Geometry(mF, 4*fold, r0=4), _Rep(u, fold)); hbB = HostBackground(ug.Geometry(mBF, 2*fold, r0=2), _Rep(uB, fold))
        print(f'fold = {fold}: cells of {4*fold} layers / {2*fold} merged pairs; p below is per supercell (cell momenta p/{fold} + 2 pi j/{fold})', flush=True)
for dS, K, pn in cases:
    sigma = (int(dS), int(K)); row = dict(Sz=int(dS), K=int(K), p_over_pi=pn)
    for name in ('one_layer', 'merged_pair'):
        cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); pk = {}
        if hook:
            hook.reset(); hook.__enter__()
        if hostbg:
            try:
                ex = xg.ExcitationGPU(hb1 if name == 'one_layer' else hbB, sigma, **({'slab_gb': slab} if slab else {}), **xopt)   # engine copies without slab_gb keep working
            except cp.cuda.memory.OutOfMemoryError:
                if hook:
                    print(f'   {name}: out of device memory while building the excitation; in use at most {hook.peak/2**30:.1f} GB before the failing allocation', flush=True)
                raise
            if hook:
                pk['construction'] = hook.peak/2**30
        elif name == 'one_layer':
            g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims'], batched=False).from_host(u); g.environments(tol=1e-12); ex = xg.ExcitationGPU(g, sigma, **xopt); g.release(); del g
        else:                                                              # merged state from the host copy, released once the excitation holds its own copy
            gB = ug.UniformGPU(geoB, uB.dims, batched=False).from_host(uB); gB.environments(tol=1e-12)
            if hook:
                pk['background'] = hook.peak/2**30; hook.reset()
            ex = xg.ExcitationGPU(gB, sigma, **xopt)
            if hook:
                pk['construction'] = hook.peak/2**30
            gB.release(); del gB
        ts = time.perf_counter()-t0
        if hook and 'construction' not in pk:
            pk['construction'] = hook.peak/2**30
        try:
            w, _, info = ex.lowest(pn*np.pi, k=nev, tol=tol, maxit=maxit, budget_gb=budget, residuals=rmode, level_tol=ltol, replay=replay, replay_host=replay_host)
        except cp.cuda.memory.OutOfMemoryError:
            if hook:
                print(f'   {name}: out of device memory in the eigen solve; construction peak {pk.get("construction", 0):.1f} GB, in use at most {hook.peak/2**30:.1f} GB before the failing allocation', flush=True)
            raise
        lv_ = sorted(info['levels'], key=lambda d: d['level'])
        res_ = [x['residual'] for x in lv_]; est_ = [x.get('residual_estimate') for x in lv_]
        if hook:
            pk['whole'] = max(hook.peak/2**30, pk.get('construction', 0)); hook.__exit__(None, None, None)
        row[name] = dict(levels=sorted(float(x) for x in w), numbers=ex.n, seconds=info['seconds'], seconds_setup=ts, applications=info['applications'],
                         worst_residual=info['worst_linear_residual'], peak_device_gb=info['peak_gb'], eigen_residuals=res_, eigen_residual_estimates=est_, residual_mode=rmode, eigen_overlaps=info.get('overlaps', {}), lanczos_cycle=info['lanczos_cycle'], maxit=maxit,
                         products_solve=info.get('products_solve'), products_replay=info.get('products_replay'), peaks_in_use_gb=pk,
                         replay=info['replay'], replay_host=info['replay_host'], seconds_solve=info['seconds_solve'], seconds_residuals=info['seconds_residuals'], products_counted=info['products_counted'], replay_info=info['replay_info'])
        ri = info.get('replay_info') or {}; rs = ri.get('stats', {})
        print(f'   S_z = {int(dS)}, K = {int(K)}, p = {pn:.2f} pi, {name}: ' + ', '.join(f'{x:.6f}' for x in sorted(w)) + f'   ({ex.n} numbers, {info["seconds"]:.0f} s + setup {ts:.0f} s, '
              f'{info["applications"]} applications, eigen residuals ({rmode}) ' + ', '.join(f'{r:.0e}' for r in res_) + ' [estimates ' + ', '.join(f'{r:.0e}' for r in est_) + ']' + ''.join(f', |<x{k.replace("-", "|x")}>| = {v:.1e}' for k, v in info.get('overlaps', {}).items()) + f', peak device memory {info["peak_gb"]:.1f} GB' + (f'; products solve {info.get("products_solve")}, replay {info.get("products_replay")}' if info.get('products_solve') is not None else '')
              + f'; seconds solve {info["seconds_solve"]:.1f} s, residuals {info["seconds_residuals"]:.1f} s (replay {ri.get("seconds_replay", 0):.1f} s, waited {rs.get("seconds_wait", 0):.1f} s on host sums); counted products {info["products_counted"]}'
              + (''.join(f'; in use, {k} {v:.1f} GB' for k, v in pk.items())) + ')', flush=True)
        del ex; gc.collect(); cp.get_default_memory_pool().free_all_blocks()   # the excitation and its step object refer to each other: free it now, not at the next collection
    row['lowered_by'] = [a-b for a, b in zip(row['one_layer']['levels'], row['merged_pair']['levels'])]
    res['cases'].append(row); json.dump(res, open(out, 'w'), indent=1)
print('done', flush=True)
