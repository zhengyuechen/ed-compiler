#!/usr/bin/env python3
"""Infinite kagome cylinder YC(2c), zero twist, on the GPU: the uniform singlet background by VUMPS
(edc_umps_gpu) and momentum-resolved S = 1 excitations on it (edc_uexc_gpu).  The numpy driver yc_uniform.py is the
same calculation on the CPU (correctness reference).

    yc_uniform_gpu.py ENGINE_DIR out.json c D1:D2:... [rings=7] [exc=K:p/pi,...] [nev=2] [excD=D:D] [tol=1e-8]
                      [starts=0] [maxit=400] [grow=finite|scale|spectrum] [save=DIR] [region2=D:D] [exc2=K:p/pi,...] [fstart=1] [load=state.pkl loadD=D] [exc0=K:p/pi,...] [etol=1e-11] [every=N] [ckpt=N]
                      [ecap=1e-6] [accept=0] [excB=Sz:K:p/pi,...] [excBD=D:D]

Unit cell and labels as yc_uniform.py (two rings = four layers; S_z and the momentum K around).  Sector sizes of a
stage (grow=optimal: sizes as spectrum, new states from the two-layer gradient, edc_ublock.optimal_expand): grow=finite (default) those of the four central bonds of a finite cylinder of `rings` rings at the same D
(CPU engine), symmetric under M -> -M and K -> -K; grow=scale: the sizes of the stage before scaled by D/D_before
(no finite run; for large D); grow=spectrum:
from the Schmidt spectrum of the stage before, continued geometrically in every sector (spectrum_dims).  Every stage starts from the enlarged state of the stage before, with fstart=1 also from the four central layers of
the finite state, and from random states when none of these converges on the first stage (or with starts=n: always);
the lowest converged candidate is kept.  Converged: gauge error <= 10 tol, or the energy rule (etol, with the gauge error
below ecap), or the gauge error below accept.  excB: excitations with B on merged layer pairs (edc_ublock; ring + the
c spins after it), at the stages excBD, next to the single-layer ones (the excitation-region test).
Per stage: energy per spin, bond energies by class, VUMPS iterations, time, peak device memory; excitations (S_z = +1,
K, p per two-ring cell) with time per momentum; region2: the same on a two-cell unit cell at p2 = 0
(per two cells).  B still sits on one layer there, so the levels are exactly the one-cell levels at p = 0 and pi: a check
of the momentum folding, not a larger region (B on merged layers: region_test.py, edc_ublock).  A level at (p, K) appears in a program whose cell translation is two
rings along times one cell around (TeNPy's Kagome lattice with Lx = 2) at P = p + 2 pi K / c."""
import sys, os, json, time, resource, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap')); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
import umps
from yc_uniform import sym_dims, bond_classes


def finite_ground_state(model, D, gpu=True, **kw):
    """The finite cylinder that fixes the first stage's sector sizes: edc_dmrg.ground_state (same sweep schedule) with the
    layer solves on the device (edc_dmrg_gpu3g.DMRGGPU3g) when gpu; the tensors are returned on the host as the CPU
    engine leaves them.  YC12 D0 = 100: 1395 s on the host."""
    if not gpu:
        return ed.ground_state(model, D, **kw)
    import edc_dmrg_gpu3g as e3g
    saved = ed.DMRG; ed.DMRG = e3g.DMRGGPU3g                            # ground_state builds DMRG(...) by its global name
    try:
        E, eng, info = ed.ground_state(model, D, **kw)
    finally:
        ed.DMRG = saved
    for r in range(len(eng.M)):
        if hasattr(eng.M[r], 'get'):
            eng.M[r] = eng.M[r].get()
    info['engine'] = getattr(eng, 'version', 'gpu'); return E, eng, info


def finite_start(eng, model, mid, cell, dims, seed=0, noise=1e-3):
    """A uniform state from the four central layers of a finite DMRG state (right-orthonormal after the engine's last
    sweep): their blocks, cut or padded to `dims` (the bond after the cell takes the sizes of the bond before it), as
    A_C, identity bond matrices, then the gauge.  A start near the right fixed point, instead of a random one."""
    import umps as _u
    rng = np.random.default_rng(seed); lat = model.lat; u = _u.Uniform(cell, dims)
    for a in range(4):
        r = mid+a; p = eng.plan[r]; bl = eng.bond[r]; kd = model.kinds[model.site_kind[r]]; half = int(lat.offset[r])//2; M = np.asarray(eng.M[r]); X = {}
        for (i, q), (Di, nq, Dj) in u.keys(a).items():
            X[(i, q)] = noise*rng.standard_normal((Di, nq, Dj))
        for q, idx in kd.blocks.items():
            s0 = int(idx[0]); nq = len(idx); qr = (int(q[0])-((int(lat.offset[r])+kd.n)//2-half), int(q[1]) % model.mod)   # layer label shift at this offset
            for i in range(p.nL):
                Di = int(p.DL[i]); w = int(p.cw[i, s0])
                if not Di or not w:
                    continue
                key = ((int(bl.m[i])-half, int(bl.k[i])), qr)
                if key not in X:
                    continue
                c0 = int(p.cst[i, s0]); B = M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, int(p.C[i]))[:, c0:c0+nq*w].reshape(Di, nq, w); T = X[key]
                a0, b0 = min(Di, T.shape[0]), min(w, T.shape[2]); T[:a0, :, :b0] += B[:a0, :, :b0]
        u.AC[a] = X; u.C[a] = {i: np.eye(d) for i, d in u.dims[a].items() if d}
    u._normalise(); u._gauge()
    return u


def spectrum_dims(g, D_new, c, floor=1e-12, shift=0):
    """Sector sizes for the next stage from the Schmidt spectrum of the converged state: in every sector the singular
    values of C continue geometrically (ratio of its last two values, at most 0.95); the D_new - D largest continued
    values (over all sectors, together with the kept ones) decide how many states each sector gets.  Sectors whose
    spectrum has died out get none; symmetric under M -> -M and K -> -K like the other rules."""
    out = []
    for b in range(4):
        u = g._cblocks(b, g.C[b]); cand = []
        for lab, Cm in u.items():
            s_ = np.linalg.svd(Cm, compute_uv=False); n0 = len(s_)
            cand += [(float(x), lab) for x in s_]
            r = min(0.95, float(s_[-1]/s_[-2])) if n0 > 1 and s_[-2] > 0 else 0.5; x = float(s_[-1])
            for _ in range(n0):                                        # at most doubling a sector per stage
                x *= r
                if x < floor:
                    break
                cand.append((x, lab))
        cand.sort(key=lambda t: -t[0]); keep = {}
        for x, lab in cand[:D_new]:
            keep[lab] = keep.get(lab, 0) + 1
        out.append(sym_dims(keep, c, (g.geo.offset[b] - g.geo.offset[0]) % 2 + shift))   # shift = -1: label sets centred half a unit lower (the other bond-charge structure of odd cylinders)
    return out


def scaled(dims, f, c, odd=(0, 0, 0, 0)):
    return [sym_dims({k: max(v, int(round(f*v))) for k, v in d.items() if v}, c, o) for d, o in zip(dims, odd)]


if __name__ == '__main__':
    outp = sys.argv[2]; c = int(sys.argv[3]); Ds = [int(x) for x in sys.argv[4].replace(':', ',').split(',')]; kw = dict(a.split('=', 1) for a in sys.argv[5:])
    lean = kw.get('lean', '0') == '1'; krylov = int(kw.get('krylov', 40))   # krylov: Lanczos vectors per layer in VUMPS                                  # batched=False: no batched transfer buffers (25.7 of 31.6 GB at YC8 D ~ 1582)
    rings = int(kw.get('rings', 7)); fstart = kw.get('fstart', '0') == '1'; etol = float(kw['etol']) if kw.get('etol') else None; nev = int(kw.get('nev', 2)); tol = float(kw.get('tol', 1e-8)); starts = int(kw.get('starts', 0)); maxit = int(kw.get('maxit', 400)); grow = kw.get('grow', 'finite'); save = kw.get('save')
    exc = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in kw['exc'].split(',')] if kw.get('exc') else []
    exc2 = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in kw['exc2'].split(',')] if kw.get('exc2') else []      # S_z = +2: a level seen in both sectors has S >= 2
    exc0 = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in kw['exc0'].split(',')] if kw.get('exc0') else []      # S_z = 0 (K = 0: trivial sector, regularised): singlets (and S >= 1)
    excD = [int(x) for x in kw['excD'].replace(':', ',').split(',')] if kw.get('excD') else Ds[-1:]
    ecap = float(kw.get('ecap', 1e-6)); accept = float(kw.get('accept', 0.0)); emaxit = int(kw.get('emaxit', 900))     # Lanczos products per level
    excB = [tuple(float(x) for x in a.split(':')) for a in kw['excB'].split(',')] if kw.get('excB') else []
    excBD = [int(x) for x in kw['excBD'].replace(':', ',').split(',')] if kw.get('excBD') else (excD if excB else [])
    cellB = geoB = None; merged = None
    if 2*c > 10:                                                   # rings of more than 10 spins (YC12): dense layer basis up to 12 spins (big_layers)
        import big_layers; big_layers.enable(ed, 12)
    m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); nsp = sum(cell.nspin)
    lat = ed.kagome_cylinder(rings, c); model = ed.Model(lat); mid = 4*((model.n//2)//4); assert mid >= 4 and mid+4 < model.n, 'more rings needed'
    dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode(); res = dict(lattice=f'infinite kagome cylinder YC{2*c}', device=dev, spins_per_cell=nsp, rings_of_the_finite_cylinder=rings, stages=[]); T0 = time.perf_counter()
    print(f'infinite YC{2*c} on {dev}: unit cell of {nsp} spins; sector sizes from {"a finite cylinder of %d rings" % rings if grow == "finite" else ("the Schmidt spectrum of the stage before" if grow == "spectrum" else "the stage before, scaled")}', flush=True)
    g = None; Dprev = None; log = print if '-v' in sys.argv else None; geo2 = None; fgpu = kw.get('fgpu', '1') == '1'   # fgpu=0: the finite cylinder on the host engine (D127-b: same energies at exact D, different paths otherwise)
    cur = {}; every = int(kw.get('every', 0)); ckpt = int(kw.get('ckpt', 0))   # every=N: one VUMPS line per N iterations; ckpt=N (with save=): the state saved every N iterations

    def vlog(msg):
        it = int(msg.split(':')[0].split()[-1])
        if log:
            log(msg)
        elif every and it % every == 0:
            print(msg, flush=True)
        if ckpt and save and it % ckpt == 0 and 'h' in cur:            # a long stage killed by the time limit keeps its last checkpoint (YC10 D = 1600, 4726173)
            hu = cur['h'].to_host(cell); os.makedirs(save, exist_ok=True)
            pickle.dump(dict(dims=hu.dims, AC=hu.AC, AL=hu.AL, AR=hu.AR, C=hu.C, e=cur['h'].e, c=c, iteration=it), open(os.path.join(save, f'yc{2*c}_checkpoint.pkl'), 'wb'))
            print(f'  checkpoint after {it} VUMPS iterations', flush=True)
    vl = vlog if (log or every or ckpt) else None
    if kw.get('load'):                                                 # continue from a saved state (save=): load=path loadD=its D
        st0 = pickle.load(open(kw['load'], 'rb')); u0 = umps.Uniform(cell, st0['dims']); u0.AC, u0.AL, u0.AR, u0.C = st0['AC'], st0['AL'], st0['AR'], st0['C']
        g = ug.UniformGPU(geo, st0['dims'], batched=not lean).from_host(u0); g.environments(tol=1e-12); g.history = [dict(error=0.0, seconds=0.0)]; Dprev = int(kw['loadD'])
        print(f'loaded {kw["load"]} (D = {Dprev}): energy per spin {g.e/nsp:.9f}', flush=True)
    region2 = [int(x) for x in kw['region2'].replace(':', ',').split(',')] if kw.get('region2') else []
    for D in Ds:
        t0 = time.perf_counter()
        eng = None
        if grow == 'finite' or g is None:
            E, eng, info = finite_ground_state(model, D, gpu=fgpu, K=0, seed=0); dims = [sym_dims(umps.dims_from_finite(eng, mid+a), c, int(lat.offset[mid+a]) % 2) for a in range(4)]; Efin = float(E)
        elif grow in ('spectrum', 'optimal'):
            dims = spectrum_dims(g, D, c); Efin = None
        else:
            dims = scaled(g.dims, D/Dprev, c, [o % 2 for o in geo.offset[:4]]); Efin = None
        tf = time.perf_counter()-t0; t1 = time.perf_counter(); cands = []
        if g is not None:
            cp.get_default_memory_pool().free_all_blocks(); u = g.to_host(cell); te = time.perf_counter()
            if grow == 'optimal':                                      # new states from the two-layer gradient on the null spaces (edc_ublock.optimal_expand)
                if merged is None:
                    import big_layers; big_layers.enable(ed, 12); mA = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); mB_ = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(7, c, tail=True), start=1))
                    merged = {0: (umps.Cell(ed, mA, [2, 3]), ug.Geometry(mA, 2, r0=2)), 1: (umps.Cell(ed, mB_, [3, 4]), ug.Geometry(mB_, 2, r0=3))}
                add = {b: {x: n - u.dims[b].get(x, 0) for x, n in dims[b].items() if n > u.dims[b].get(x, 0)} for b in range(4)}
                g.release()                                            # the previous stage lives on the host now (u); the merged environments need the card
                u, _, add = ub.optimal_expand(u, merged, add=add)
            else:
                u.grow(dims); g.release()                              # the previous stage lives on the host (u): one state on the card, not two
            te = time.perf_counter()-te; h = ug.UniformGPU(geo, u.dims, batched=not lean).from_host(u); cur['h'] = h; h.vumps(tol=tol, maxit=maxit, log=vl, etol=etol, err_cap=ecap, krylov=krylov); cands.append(('grown', h))
            print(f'  D = {D}, grown from the stage before ({grow}, enlargement {te:.0f} s): energy per spin {h.e/nsp:.9f}, error {h.history[-1]["error"]:.1e} after {len(h.history)} iterations (stopped by {h.stop})', flush=True)
        if fstart and eng is not None:                                   # start from the central layers of the finite state
            u = finite_start(eng, model, mid, cell, dims); h = ug.UniformGPU(geo, u.dims, batched=not lean).from_host(u); cur['h'] = h; h.vumps(tol=tol, maxit=maxit, log=vl, etol=etol, err_cap=ecap, krylov=krylov); cands.append(('finite', h))
            print(f'  D = {D}, from the finite state: energy per spin {h.e/nsp:.9f}, error {h.history[-1]["error"]:.1e} after {len(h.history)} iterations', flush=True)
        del eng
        ok = lambda h: h.history[-1]['error'] <= max(10*tol, accept) or getattr(h, 'stop', '') == 'energy'
        if (g is None and not cands) or (Dprev is None and cands and not any(ok(x[1]) for x in cands)) or starts:
            for seed in range(1, (starts or 3)+1):
                u = umps.Uniform.random(cell, dims, seed=seed); h = ug.UniformGPU(geo, u.dims, batched=not lean).from_host(u); cur['h'] = h; h.vumps(tol=tol, maxit=maxit, log=vl, etol=etol, err_cap=ecap, krylov=krylov); cands.append((f'random {seed}', h))
                print(f'  D = {D}, random start {seed}: energy per spin {h.e/nsp:.9f}, error {h.history[-1]["error"]:.1e} after {len(h.history)} iterations', flush=True)
        good = [x for x in cands if ok(x[1])]; origin, g = min(good, key=lambda x: x[1].e) if good else min(cands, key=lambda x: x[1].history[-1]['error'])
        converged = bool(good); tv = time.perf_counter()-t1; Dprev = D
        u = g.to_host(cell); t2 = time.perf_counter(); cls, eb = bond_classes(u, m5); tc = time.perf_counter()-t2                  # bond classes on the host from A_C, A_R
        if save:
            os.makedirs(save, exist_ok=True); pickle.dump(dict(dims=g.dims, AC=u.AC, AL=u.AL, AR=u.AR, C=u.C, e=g.e, c=c), open(os.path.join(save, f'yc{2*c}_D{D}.pkl'), 'wb'))
        it_s = [hh['seconds'] for hh in g.history]; per_it = (it_s[-1]/len(it_s)) if it_s else 0.0
        st = dict(D=D, converged=converged, start=origin, candidates=[dict(start=n_, E_per_spin=x.e/nsp, error=x.history[-1]['error'], iterations=len(x.history)) for n_, x in cands],
                  bond_dimensions=[int(b.dims.sum()) for b in g.bond[:4]], sectors=[int((b.dims > 0).sum()) for b in g.bond[:4]], E_per_spin=g.e/nsp, E_per_spin_from_bonds=eb, classes=cls,
                  iterations=len(g.history), error=g.history[-1]['error'], seconds_finite=tf, seconds_vumps=tv, seconds_per_iteration=per_it, seconds_classes=tc, finite_energy=Efin,
                  peak_device_gb=g.peak_gb, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, excitations=[])
        print(f'D = {D}' + ('' if converged else ' NOT CONVERGED (kept for the record, not used further)') + f' [{origin}]: bond dimensions {st["bond_dimensions"]} in {st["sectors"]} sectors; energy per spin {st["E_per_spin"]:.9f} '
              f'(from the bond classes {eb:.9f}); {st["iterations"]} iterations, error {st["error"]:.1e}; finite cylinder {tf:.0f} s, VUMPS {tv:.0f} s ({per_it:.2f} s per iteration); peak device memory {g.peak_gb:.2f} GB', flush=True)
        print('   ' + '   '.join(f'{k}: {v:+.6f}' for k, v in cls.items()), flush=True)
        if D in excD and converged:
            exs = {}
            for dS, K, pn in [(1, K, pn) for K, pn in exc] + [(2, K, pn) for K, pn in exc2] + [(0, K, pn) for K, pn in exc0]:
                ts = 0.0
                if (dS, K) not in exs:
                    t0 = time.perf_counter(); exs[(dS, K)] = xg.ExcitationGPU(g, (dS, K)); ts = time.perf_counter()-t0
                ex = exs[(dS, K)]; w, _, info = ex.lowest(pn*np.pi, k=nev, tol=1e-7, maxit=emaxit)
                st['excitations'].append(dict(Sz=dS, K=K, p_over_pi=pn, levels=[float(x) for x in w], numbers=ex.n, seconds=info['seconds'], seconds_setup=ts, applications=info['applications'],
                                              worst_residual=info['worst_linear_residual'], peak_device_gb=info['peak_gb'], eigen_residuals=[lv['residual'] for lv in sorted(info['levels'], key=lambda d: d['level'])], P_over_pi=(pn + 2*K/c) % 2, screw_momenta_over_pi=[(pn/2 + K/c) % 2, (pn/2 + K/c + 1) % 2]))
                print(f'   S_z = +{dS}, K = {K}, p = {pn:.4f} pi (P = {(pn + 2*K/c) % 2:.3f} pi): ' + ', '.join(f'{x:.6f}' for x in w) + f'   ({ex.n} numbers, {info["seconds"]:.0f} s + setup {ts:.0f} s, '
                      f'{info["applications"]} applications, worst linear residual {info["worst_linear_residual"]:.1e}, peak device memory {info["peak_gb"]:.2f} GB)', flush=True)
            del exs
        if D in region2 and converged:                                 # two-cell unit cell, B still on one layer: p2 = 0 holds p = 0 and pi (folding check)
            if geo2 is None:
                m9 = ed.Model(ed.kagome_cylinder(9, c)); geo2 = ug.Geometry(m9, 8, r0=8)
            big = ug.replicate(g, geo2); st['region2'] = []
            for K in sorted({K for K, _ in exc}):
                t0 = time.perf_counter(); ex = xg.ExcitationGPU(big, (1, K)); ts = time.perf_counter()-t0; w, _, info = ex.lowest(0.0, k=4, tol=1e-7)
                one = sorted(x for e in st['excitations'] if e['K'] == K and e.get('Sz', 1) == 1 and e['p_over_pi'] in (0.0, 1.0) for x in e['levels'])
                st['region2'].append(dict(K=K, p2_over_pi=0.0, levels=[float(x) for x in w], one_cell_levels_p0_and_pi=one, numbers=ex.n, seconds=info['seconds'], seconds_setup=ts, applications=info['applications'], peak_device_gb=info['peak_gb']))
                print(f'   two-cell region, S_z = +1, K = {K}, p2 = 0 (holds p = 0 and pi): ' + ', '.join(f'{x:.6f}' for x in w) + f'   one-cell levels at p = 0, pi: ' + ', '.join(f'{x:.6f}' for x in one)
                      + f'   ({ex.n} numbers, {info["seconds"]:.0f} s + setup {ts:.0f} s)', flush=True)
                del ex
            del big
        if D in excBD and excB and converged:                            # B on merged layer pairs (ring + the c spins after it): the excitation-region test
            if cellB is None:
                import big_layers; big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); geoB = ug.Geometry(mB, 2, r0=2)
            t0 = time.perf_counter(); uB = ub.block_uniform(u, cellB); iso, acB = ub.gauge_errors(uB); gB = ug.UniformGPU(geoB, uB.dims, batched=False).from_host(uB); gB.environments(tol=1e-12); del uB
            st['merged_pair'] = dict(E_per_spin=gB.e/nsp, isometry_error=iso, gauge_error=acB, seconds=time.perf_counter()-t0, excitations=[])
            print(f'   merged pairs: energy per spin {gB.e/nsp:.12f} (difference {abs(gB.e-g.e)/nsp:.1e}), |A_L^T A_L - 1| {iso:.1e}, |A_L C - A_C| {acB:.1e}', flush=True)
            for dS, K, pn in excB:
                cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); ex = xg.ExcitationGPU(gB, (int(dS), int(K))); ts = time.perf_counter()-t0; w, _, info = ex.lowest(pn*np.pi, k=nev, tol=1e-7, maxit=emaxit)
                one = [e['levels'] for e in st['excitations'] if e.get('Sz', 1) == int(dS) and e['K'] == int(K) and abs(e['p_over_pi']-pn) < 1e-12]
                st['merged_pair']['excitations'].append(dict(Sz=int(dS), K=int(K), p_over_pi=pn, levels=[float(x) for x in w], one_layer_levels=one[0] if one else None, numbers=ex.n, seconds=info['seconds'],
                                                            seconds_setup=ts, applications=info['applications'], worst_residual=info['worst_linear_residual'], peak_device_gb=info['peak_gb'], eigen_residuals=[lv['residual'] for lv in sorted(info['levels'], key=lambda d: d['level'])]))
                print(f'   merged pair, S_z = {int(dS)}, K = {int(K)}, p = {pn:.4f} pi: ' + ', '.join(f'{x:.6f}' for x in w) + ('   one layer: ' + ', '.join(f'{x:.6f}' for x in one[0]) if one else '')
                      + f'   ({ex.n} numbers, {info["seconds"]:.0f} s + setup {ts:.0f} s, {info["applications"]} applications, peak device memory {info["peak_gb"]:.1f} GB)', flush=True)
                del ex
            del gB; cp.get_default_memory_pool().free_all_blocks()
        res['stages'].append(st); json.dump(res, open(outp, 'w'), indent=1)
