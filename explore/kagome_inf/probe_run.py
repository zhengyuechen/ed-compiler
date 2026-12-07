#!/usr/bin/env python3
"""Probe-started spectra of a saved infinite YC state: source vector of O(p)|psi> in the one-layer
and the two-layer (merged pairs) excitation spaces, its Lanczos continued fraction, poles and weights, B(t), and (check=1)
the ground-state checks: |y|^2 against the correlation sum S(p), the first moment against the double commutator (cell total).

    probe_run.py ENGINE_DIR state.pkl OUT.json [probes=total,ab,abc] [ps=0.1,0.2] [m=150] [space=one|two|both]
                 [check=0|1] [levels=0|1] [slab=GB] [sparse=N] [tmax=60] [dt=0.1] [log=50] [K=0] [hostvec=0|1]

Probes (S^+ components; for a spin singlet S^zz = S^{+-}/2), cell = two rings and the two layers between them:
  total  sum of S^+ over the cell (cell total spin; zero at p = 0 on a singlet)
  ab     S_A^+ - S_B^+ (sublattice difference)
  abc    S_A^+ + S_B^+ - 2 S_C^+ (the other non-total combination of the three spins of a triangle)
Sublattices from the coordinates: a ring of the cell holds A and B (A at y = 0 mod 1 on the first ring, y = 1/2 mod 1 on
the second: up triangles A(0) B(1/2) C(1/4)), the layers hold C (y = 1/4, 3/4 mod 1).  p in units of pi per cell.
Complex momenta (p != 0, pi) go through ExcitationGPU._apply_split, also with chunked slabs (about twice the memory of a real run)."""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import edc.umps.block as ub
import edc.umps.probe as pr
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; outp = sys.argv[3]
probes = kw.get('probes', 'total,ab,abc').split(','); ps = [float(x) for x in kw.get('ps', '0.1,0.2').split(',')]; m = int(kw.get('m', 150))
spaces = {'one': ['one'], 'two': ['two'], 'both': ['one', 'two']}[kw.get('space', 'both')]; check = kw.get('check', '0') == '1'; levels = kw.get('levels', '0') == '1'
slab = float(kw['slab']) if kw.get('slab') else None; tmax = float(kw.get('tmax', 60)); dt = float(kw.get('dt', 0.1)); log = int(kw.get('log', 50)); K = int(kw.get('K', 0)); hostvec = kw.get('hostvec', '0') == '1'
COEF = dict(total=dict(A=1.0, B=1.0, C=1.0), ab=dict(A=1.0, B=-1.0, C=0.0), abc=dict(A=1.0, B=1.0, C=-2.0))
big_layers.enable(ed, 12)
if kw.get('sparse'):
    import edc.dmrg.sparse_layers as esl; esl.enable(ed, int(kw['sparse']), 20)


def sublattices(cell, merged):
    """Labels A, B, C of the spins of every cell layer (see the docstring), with the counts checked (2c of each per cell)."""
    out = []
    for a in range(cell.L):
        kd = cell.kind[a]; ring = a if merged else a//2; asub = 0.0 if ring == 0 else 0.5; csub = 0.25 if ring == 0 else 0.75; lab = []
        for s in kd.sub:
            s = float(s)
            if abs(s - 0.25) < 1e-9 or abs(s - 0.75) < 1e-9:
                assert abs(s - csub) < 1e-9, f'cell layer {a}: a C spin at y = {s} mod 1, expected {csub}'
                lab.append('C')
            elif abs(s - asub) < 1e-9:
                lab.append('A')
            else:
                assert abs(s - (0.5 - asub)) < 1e-9, f'cell layer {a}: spin at y = {s} mod 1'
                lab.append('B')
        out.append(lab)
    cnt = {x: sum(l.count(x) for l in out) for x in 'ABC'}; assert cnt == dict(A=2*c, B=2*c, C=2*c), f'sublattice counts {cnt}'
    return out


def phases(cell, a):
    """e^{2 pi i K y / c} for the spins of cell layer a (transverse momentum K; 1 for K = 0)."""
    kd = cell.kind[a]; y = np.array([float(cc) + float(s) for cc, s in zip(kd.cell, kd.sub)]); return np.exp(2j*np.pi*K*y/c)


m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
geo = ug.Geometry(m5, 4, r0=4); bd = [int(sum(v for v in d.values())) for d in st['dims']]; nspin = 6*c
sp_ = dict(one=(cell, u, geo, False))
if 'two' in spaces:
    t0 = time.perf_counter(); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
    sp_['two'] = (cellB, uB, ug.Geometry(mB, 2, r0=2), True); print(f'merged model and state {time.perf_counter()-t0:.0f} s', flush=True)
print(f'YC{2*c} state {sys.argv[2]}: bond dimensions {bd}; probes {probes}, p/pi {ps}, {m} Lanczos steps, spaces {spaces}, K = {K}', flush=True)
t = np.arange(0.0, tmax + dt/2, dt); res = dict(state=sys.argv[2], c=c, K=K, bond_dimensions=bd, probes=probes, coefficients=COEF, ps=ps, m=m, spaces=spaces, t=t[::5].tolist(), runs=[])
for name in spaces:
    cl, uu, gg, merged = sp_[name]; lab = sublattices(cl, merged); cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter()
    ex = xg.ExcitationGPU(pr.HostBackground(gg, uu), (1, K), **({'slab_gb': slab} if slab else {}))
    ex.split_complex = True                                             # complex momenta through the real grouped steps (test_split_apply.py)
    print(f'{name}: excitation space S_z = +1, K = {K}: {ex.n} parameters, set up {time.perf_counter()-t0:.0f} s, chunked {ex.chunked}, energy per spin {ex.e/nspin:.10f}', flush=True)
    for pn in ps:
        p = pn*np.pi
        lev = None
        if levels:
            w0, _, li = ex.lowest(p, k=2, tol=1e-8); lev = sorted(float(x) for x in w0)
        for pb in probes:
            # the cell total spin at p = 0 is S^+_total: zero on a singlet; what is left measures the spin-rotation breaking of the
            # U(1) state (subtracted in the first-moment check: F(p) - F(0) against the double commutator)
            coeffs = [np.array([COEF[pb][x] for x in lab[a]])*phases(cl, a) for a in range(cl.L)]
            coeffs = [cc.real if not np.any(cc.imag) else cc for cc in coeffs]
            ops = pr.linear_ops(cl, coeffs, '+', K)
            y, si = pr.source(ex, uu, ops, p)
            if si['norm2'] < 1e-20:
                print(f'   {name} {pb:5s} p = {pn:.3f} pi: |y|^2 = {si["norm2"]:.1e}, no spectrum', flush=True); res['runs'].append(dict(space=name, probe=pb, p_over_pi=pn, source=si)); continue
            lz = pr.lanczos(ex, y, p, m=m, log=log, host=hostvec); del y; cp.get_default_memory_pool().free_all_blocks()
            th, w = pr.poles(lz); B = pr.autocorrelation(th, w, t); ttr = pr.trusted_time(lz, t)
            keep = np.argsort(-w)[:60]
            rec = dict(space=name, probe=pb, p_over_pi=pn, source=si, S_tangent=si['norm2'], first_moment=lz['alpha'][0]*lz['norm2'], mean_frequency=lz['alpha'][0],
                       alpha=lz['alpha'], beta=lz['beta'], products=lz['products'], seconds_lanczos=lz['seconds'], poles=th.tolist(), weights=w.tolist(),
                       t_trusted_lanczos=ttr, B_re=B.real[::5].tolist(), B_im=B.imag[::5].tolist(), lowest_levels=lev,
                       weight_below={f'{x:.2f}': float(w[th < x].sum()/w.sum()) for x in (0.2, 0.3, 0.5, 1.0)})
            low = [(float(th[j]), float(w[j]/w.sum())) for j in np.argsort(th) if w[j]/w.sum() > 1e-3][:4]
            line = (f'   {name} {pb:5s} p = {pn:.3f} pi: S = |y|^2 {si["norm2"]:.10f} (GMRES {si["gmres_residual"]:.0e}, A_L part {si["removed_by_projection"]:.1e}), first moment {rec["first_moment"]:.10f}, '
                    f'mean omega {lz["alpha"][0]:.6f}; poles (omega, weight share) {[(round(a, 6), round(b, 4)) for a, b in low]}; weight below 0.2/0.3/0.5: '
                    f'{rec["weight_below"]["0.20"]:.4f}/{rec["weight_below"]["0.30"]:.4f}/{rec["weight_below"]["0.50"]:.4f}; B(t) trusted (Lanczos depth) to t = {ttr:.1f}; '
                    f'{lz["products"]} products, {lz["seconds"]:.0f} s' + (f'; lowest levels {[round(x, 8) for x in lev]}' if lev else ''))
            if check:                                                  # ground-state quantities: from the one-layer cell in both spaces (merged 18-spin blocks are too large on the host)
                if name == 'one':
                    ops1 = ops
                else:
                    lab1 = sublattices(cell, False); c1 = [np.array([COEF[pb][x] for x in lab1[a]])*phases(cell, a) for a in range(cell.L)]
                    ops1 = pr.linear_ops(cell, [cc.real if not np.any(cc.imag) else cc for cc in c1], '+', K)
                t1 = time.perf_counter(); S, G = pr.structure_factor_host(u, ops1, [p, -p]); rec['S_host'] = S; rec['G'] = [[float(g.real), float(g.imag)] for g in G]
                rec['S_relative_difference'] = (si['norm2'] - S[0])/S[0]; line += f'\n      check: S(p) from correlations {S[0]:.10f} (S(-p) {S[1]:.10f}), relative difference {rec["S_relative_difference"]:.1e}, {len(G)-1} cells, {time.perf_counter()-t1:.0f} s'

            if pb == 'total' and K == 0:                                  # cheap: bond correlations of the cell boundary
                F, d = pr.first_moment_total(u, cell, p); rec['first_moment_double_commutator'] = F; rec['double_commutator_parts'] = d   # one-layer cell: the same state
                line += f'\n      first moment from the double commutator {F:.10f} (Lanczos {rec["first_moment"]:.10f}; their difference {rec["first_moment"]-F:.3e} should be the p = 0 value, the spin-rotation breaking)'
            print(line, flush=True); res['runs'].append(rec); json.dump(res, open(outp, 'w'), indent=1, default=float)
    del ex; cp.get_default_memory_pool().free_all_blocks()
print('probe_run: done', flush=True)
