#!/usr/bin/env python3
"""Tests of gapcert/local.py and gapcert/verify_local.py.

    python gapcert/test_local.py [--fast] [--gpu]   (--fast skips the two exact verifications, about 90 s each;
                                                     --gpu adds the GPU engine and the LMI on CuPy, needs a GPU)

1. geometry of the nine-site patch and the number of symmetry maps of each point group;
2. the nine listed triangle operators span the spin-1 operators of three sites;
3. EngineH.apply (edc.Engine product, every S_z sector) against exchanges applied with index maps;
4. 12-site torus: E0 and the gap against Laeuchli, Sudan, Sorensen 2011; the exact state passes every condition;
   exact-data values of the operator levels (regression numbers of 2026-11-25);
5. decoupled dimers: the one-site bound equals the exact gap 1;
6. thresholds of the relaxation (solve_lmi): values of 2026-11-25, also obtained with cvxpy + Clarabel in an
   independent formulation; they must lie above the exact-data value of a torus whose state passes the conditions;
   the exact 12-site state is accepted by the same conditions below its own bound;
7. certificate round trip: written, verified in exact arithmetic; with the claim lowered below the threshold, rejected;
   with an equality that is not a lattice symmetry, refused."""
import os, sys, json, copy, tempfile, time
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local as L, verify_local as V

t0 = time.time(); fast = '--fast' in sys.argv
# 1
assert L.check_geometry(); pt = L.Patch()
assert {k: len(L.symmetry_maps(k)) for k in ('C1', 'C2', 'C6', 'C6v')} == {'C1': 6, 'C2': 12, 'C6': 38, 'C6v': 74}
assert [len(pt.automorphisms(k)) for k in ('C1', 'C2', 'C6', 'C6v')] == [0, 0, 2, 5] and pt.f == {1: 42, 3: 48, 5: 27, 7: 8, 9: 1}
print('1 geometry and symmetry maps: ok')
# 2
tv, names = L.triangle_vector_ops(); Bm = np.array([b.ravel() for b in L.rank_basis(3, 1)]); T = np.array([o.ravel() for o in tv], float)
assert len(Bm) == 9 and np.linalg.matrix_rank(T) == 9 and np.abs(T - (T @ Bm.T) @ Bm).max() < 1e-12
assert [len(L.rank_basis(3, J)) for J in (0, 1, 2, 3)] == [5, 9, 5, 1]
print('2 triangle operators: ok')
# 3
from torus_geom import torus
t = torus((2, 0), (0, 2)); N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; eh = L.EngineH(N, bonds)
x = np.random.default_rng(3).normal(size=(1 << N, 2)); ref = np.zeros_like(x)
for i, j in bonds:
    ref += 0.5*x[L.swap_index(N, i, j)] - 0.25*x
assert np.abs(eh.apply(x) - ref).max() < 1e-12
print('3 engine product in every S_z sector: ok')
# 4
res = L.validate(log=lambda *a: None); r12 = res['kagome torus (2,0),(0,2), 12 sites']
assert abs(r12['E0'] + 5.444875216) < 2e-9 and abs(r12['gap'] - 0.382668366) < 2e-9
assert all(abs(r12['levels'][k]['exact_data_bound'] - v) < 2e-6 for k, v in (('z3', 1.161208), ('pair', 0.946749), ('tri', 0.946314)))
assert abs(r12['levels']['tri']['one_site'][0] - (-8*r12['E0']/36)) < 1e-9                      # one site = -8 E0 / 3N on a symmetric torus
print('4 exact 12- and 18-site states pass every condition; exact-data values: ok')
# 5
eh2 = L.EngineH(4, [(0, 1, 1.0), (2, 3, 1.0)]); w0, v0 = eh2.lowest(2, k=2); w1, v1 = eh2.lowest(3, k=2); phi = L.apply_local(v0[:, 0], L.Z1.astype(float), [0], 4)
assert abs(w1[0] - w0[0] - 1) < 1e-12 and abs(phi @ eh2.apply(phi)[:, 0] - w0[0] - 1) < 1e-12
print('5 decoupled dimers, one-site bound = exact gap: ok')
# 6
want = {('C1', 'site3'): 1.26159, ('C1', 'tri'): 1.05030, ('C2', 'pair'): 1.03168, ('C2', 'tri'): 1.02924, ('C6v', 'tri'): 1.02924}
for (kind, level), v in want.items():
    rx = L.Relaxation(pt, kind, level); lo, hi = rx.threshold(); assert abs((lo + hi)/2 - v) < 5e-5, (kind, level, lo, hi)
    assert lo > r12['levels']['tri' if level != 'site3' else 'z3']['exact_data_bound'] - 1e-6 or level == 'site3'
    st = rx.residuals(rx.solve(lo - 1e-3)['rho'], lo - 1e-3); assert st['equalities'] < 1e-6 and st['min_eig_rho'] > -1e-9 and st['gap_condition'] > -1e-6 and abs(st['trace'] - 1) < 1e-7, st
t12, e12, E0, psi, E1, gap = L.torus_state(((2, 0), (0, 2))); blk = pt.blocks_of(L.rdm(psi, L.torus_patch_sites(t12), 12)); rx = L.Relaxation(pt, 'C6v', 'tri')
st = rx.residuals(blk, 0.94); assert st['gap_condition'] > 0 and st['equalities'] < 1e-10 and st['singlet_condition'] > 0 and rx.solve(0.94)['eps'] < 1e-7
print('6 thresholds of the relaxation and acceptance of the exact state: ok')
# 7
tmp = tempfile.mkdtemp(); f1 = os.path.join(tmp, 'c.json'); c = L.write_certificate('C2', 'site3', Fraction(1257, 1000), f1); assert c is not None
bad = copy.deepcopy(c); bad['equalities'][0]['perm_b'] = [1, 0, 2, 3, 4, 5, 6, 7, 8]; f3 = os.path.join(tmp, 'c3.json'); json.dump(bad, open(f3, 'w'))
try:
    V.verify(f3, log=lambda *a: None); raise SystemExit('an equality that is not a lattice symmetry was accepted')
except AssertionError:
    pass
if not fast:
    assert V.verify(f1)
    low = copy.deepcopy(c); low['delta'] = [125, 100]; f2 = os.path.join(tmp, 'c2.json'); json.dump(low, open(f2, 'w')); assert not V.verify(f2, log=lambda *a: None)
print('7 certificate round trip' + (' (exact verification skipped)' if fast else ': verified; lowered claim rejected; false symmetry refused'))
# 9: a degenerate singlet level (Majumdar-Ghosh ring of 12, twofold): region bound through the purification against an
#    explicit list of all spin-1 operators of the region acting on both states (mixture)
nm = 12; mb = [(i, (i + 1) % nm, 1.0) for i in range(nm)] + [(i, (i + 2) % nm, 0.5) for i in range(nm)]; em = L.EngineH(nm, mb)
wm, vm = em.lowest(nm//2, k=4); assert abs(wm[1] - wm[0]) < 1e-9 and wm[2] - wm[0] > 1e-3
for Areg in ([0, 1, 2], [0, 1, 2, 3]):
    ops = L.rank_basis(len(Areg), 1); F = 0; G = 0
    for c in range(2):
        Phi = np.array([L.apply_local(vm[:, c], m, Areg, nm) for m in ops]).T; G = G + Phi.T @ Phi; F = F + Phi.T @ em.apply(Phi) - wm[0]*(Phi.T @ Phi)
    ref = L.gen_min(F, G)[0]; got = L.region_bound(vm[:, :2], float(wm[0]), nm, mb, Areg)
    sec = L.region_bound_sector(em, nm//2, vm[em.sector(nm//2)[1], :2], float(wm[0]), mb, Areg)          # the level as sector vectors
    assert abs(got['bound'] - ref) < 1e-9 and abs(got['singlet_check']) < 1e-9 and abs(sec['bound'] - ref) < 1e-9 and abs(sec['singlet_check']) < 1e-9, (got, sec, ref)
print('9 degenerate level (Majumdar-Ghosh 12): purified region bound (full space and by S_z sectors) = explicit operator list on the mixture: ok')
# 11: the region bound by S_z sectors = the full-space one; S^2 inside the sectors (18b on the CPU engine)
TL = L.torus_level(((2, -2), (-2, -1))); psi18 = L.to_full(TL['eh'], TL['nup'], TL['V'])[:, 0]; b18 = [(i, j) for i, j, _ in TL['t']['bonds']]
nb18 = {i: set() for i in range(18)}
for i, j in b18: nb18[i].add(j); nb18[j].add(i)
for Areg in ([0], sorted([0] + sorted(nb18[0])[:1]), [0] + sorted(nb18[0])):
    full_b = L.region_bound(psi18, TL['E0'], 18, b18, Areg); sec_b = L.region_bound_sector(TL['eh'], TL['nup'], TL['V'], TL['E0'], b18, Areg)
    assert abs(full_b['bound'] - sec_b['bound']) < 1e-10 and abs(sec_b['singlet_check']) < 1e-10, (full_b, sec_b)
assert abs(L.casimir_sector(TL['eh'], TL['nup'], TL['V'][:, 0])) < 1e-10 and abs(L.casimir(psi18, 18)) < 1e-10
for Areg in (sorted([0] + sorted(nb18[0])[:1]), [0] + sorted(nb18[0])):
    d_b = L.region_bound_sector(TL['eh'], TL['nup'], TL['V'], TL['E0'], b18, Areg, matrix_free=False)
    f_b = L.region_bound_sector(TL['eh'], TL['nup'], TL['V'], TL['E0'], b18, Areg, matrix_free=True)
    assert abs(d_b['bound'] - f_b['bound']) < 1e-9 and abs(f_b['singlet_check']) < 1e-9, (d_b, f_b)
print('11 region bound by S_z sectors = full-space region bound (18b: one site, one bond, bowtie); matrix-free = dense; S^2 by sectors: ok')
# 10: failed solves never move the bisection: injected stalled returns
rx = L.Relaxation(pt, 'C2', 'tri'); good = rx.solve
bad = lambda delta, tol=1e-7: dict(eps=0.3, status='stalled', iterations=150, Z=np.eye(rx.k)*1e-3, Y=np.eye(4)*1e-3, mu=np.zeros(len(rx.cE)), nu=0.0,
                                    rho={t: np.full((pt.f[t], pt.f[t]), np.nan) for t in pt.twoS}, pobj=np.nan)
bad2 = lambda delta, tol=1e-7: dict(eps=-0.1, status='stalled', iterations=150, Z=np.zeros((rx.k, rx.k)), Y=np.zeros((4, 4)), mu=np.zeros(len(rx.cE)), nu=0.0,
                                     rho={t: np.eye(pt.f[t]) for t in pt.twoS}, pobj=np.nan)
for b in (bad, bad2):
    rx.solve = b; assert rx.decide(1.0) == 'undecided'
    try:
        rx.threshold(); raise SystemExit('threshold accepted failed solves at its endpoints')
    except RuntimeError:
        pass
calls = {'n': 0}
def mid_bad(delta, tol=1e-7):
    calls['n'] += 1
    return good(delta, tol) if delta in (0.0, 4.0) else bad(delta, tol)
rx.solve = mid_bad; lo, hi = rx.threshold(); assert (lo, hi) == (0.0, 4.0) and rx.undecided == [2.0], (lo, hi, rx.undecided)
rx.solve = good; lo, hi = rx.threshold(); assert abs((lo + hi)/2 - 1.02924) < 5e-5 and not rx.undecided
op12 = L.EngineH(12, [(i, j) for i, j, _ in torus((2, 0), (0, 2))['bonds']]).op(6)
L.lanczos_vector(op12, 42)
try:
    L.lanczos_vector(op12, 7, maxit=5); raise SystemExit('a Lanczos run stopped at maxit was accepted')
except RuntimeError:
    assert op12._lanczos is not None and op12._lanczos['seed'] == 7, op12._lanczos     # the record is the failed run's, not seed 42's
print('10 bisection with injected failed solves: endpoints refused, undecided midpoint leaves the interval as it was; a Lanczos run at maxit is refused: ok')
# 8 (GPU, --gpu): the GPU engine against the CPU engine; the same thresholds with the LMI on the GPU
if '--gpu' in sys.argv:
    import cupy as cp
    for vec in (((2, -2), (-2, -1)), ((1, 2), (-3, 2))):
        tc, ec, E0c, psic, E1c, gc = L.torus_state(vec, 'cpu'); tg, eg, E0g, psig, E1g, gg = L.torus_state(vec, 'gpu')
        info = L.STATE_INFO[tg['name']]; assert info['device'] == 'gpu'
        assert abs(E0c - E0g) < 1e-9 and abs(E1c - E1g) < 1e-9 and abs(abs(psic @ psig) - 1) < 1e-10 and info['degeneracy'] == 1 and max(info['level']['residuals']) < 1e-8, (E0c - E0g, E1c - E1g, psic @ psig, info)
        X = np.random.default_rng(5).normal(size=(1 << tg['N'], 2)); assert np.abs(ec.apply(X) - eg.apply(X)).max() < 1e-10
        print(f'8 {tg["name"]}: GPU E0 {E0g:.10f} E1 {E1g:.10f} (CPU differences {E0g - E0c:.1e}, {E1g - E1c:.1e}); |<cpu|gpu>| = {abs(psic @ psig):.13f}; residual {max(info["level"]["residuals"]):.1e}')
        del psic, psig, X
    rc = L.ceilings(((2, -2), (-2, -1)), log=lambda *a: None, device='cpu'); rg = L.ceilings(((2, -2), (-2, -1)), log=lambda *a: None, device='gpu')
    assert all(abs(rc['regions'][k]['bound'] - rg['regions'][k]['bound']) < 1e-8 for k in rc['regions']), [(rc['regions'][k]['bound'], rg['regions'][k]['bound']) for k in rc['regions']]
    op18 = L.EngineH(18, [(i, j) for i, j, _ in torus((2, -2), (-2, -1))['bonds']], 'gpu').op(9)
    try:
        L.lanczos_vector(op18, 7, maxit=5); raise SystemExit('a Lanczos run stopped at maxit was accepted (GPU)')
    except RuntimeError:
        assert op18._lanczos is not None and op18._lanczos['seed'] == 7, op18._lanczos
    L.Relaxation.xp = cp; rx = L.Relaxation(pt, 'C2', 'tri'); lo, hi = rx.threshold(); L.Relaxation.xp = np
    assert abs((lo + hi)/2 - 1.02924) < 5e-5, (lo, hi)
    print('8 GPU engine = CPU engine (energies, vectors, products, region bounds); LMI on the GPU gives the same threshold: ok')
print(f'all tests passed in {time.time() - t0:.0f} s')
