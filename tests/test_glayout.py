#!/usr/bin/env python3
"""edc.ed.glayout.LayoutEngine against edc.ed.sub.SubEngine, block by block.
For every S_z sector and every block of edc.hubbard.sym.sectors: the dimension; the whole spectrum (blocks up to 200
states) or the lowest level through the shared Lanczos (larger blocks).  Lattices: kagome (three sublattices),
triangular (three classes of cells), square (2 x 2 cell, four parts).  Models: J1-J2, XXZ, a third shell (bonds inside
one part).  Also: several levels, retune, operator (structure factor), batched; single-precision vectors (product against
the double-precision engine, the energy of a vector without a second vector, the energy of the Ritz vector of a run);
complex blocks in their real form (real_form=True: the whole spectrum of small blocks from the matrix on the real
coordinates, the lowest three levels of larger ones, against the complex block of SubEngine).
Usage: test_glayout.py [gpu] [quick]"""
import sys, time
import numpy as np
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.sub as edc_sub, edc.ed.glayout as edc_glayout, edc.ed.measure as em

device = 'gpu' if 'gpu' in sys.argv else 'cpu'; quick = 'quick' in sys.argv


def xxz(cl, shells, delta=1.0):
    m = edc.SpinHalfModel(cl.N)
    for sh, Jv in enumerate(shells, start=1):
        if Jv:
            for a, b in cl.bonds(sh):
                m.exchange(a, b, Jv); m.zz(a, b, Jv*delta)
    return m


def dense(e):
    xp = e.xp; dt = np.float64 if e.real else np.complex128; Hm = np.zeros((e.dim, e.dim), dt); x = xp.zeros(e.dim, dt); y = xp.zeros(e.dim, dt)
    for j in range(e.dim):
        x[:] = 0; x[j] = 1; e.matvec(x, y); Hm[:, j] = y.get() if xp is not np else y
    return Hm


def dense_real(e):
    """Matrix of a real form on its real coordinates: the real parts of all rows, then the imaginary parts of the rows
    that are not self-conjugate.  Checks that it is symmetric and that self-conjugate rows stay real."""
    xp = e.xp; sc = np.zeros(e.dim, bool); rows = e.selfconjugate_rows(); sc[rows.get() if xp is not np else rows] = True; free = np.flatnonzero(~sc)
    cols = [(r, 1.0) for r in range(e.dim)] + [(int(r), 1j) for r in free]; Mr = np.zeros((len(cols), len(cols))); x = xp.zeros(e.dim, e.dtype); y = xp.zeros(e.dim, e.dtype)
    for j, (r, val) in enumerate(cols):
        x[:] = 0; x[r] = val; e.matvec(x, y); yv = y.get() if xp is not np else y
        assert not sc.any() or np.abs(yv.imag[sc]).max() < 1e-12, 'a self-conjugate row left the real line'
        Mr[:, j] = np.concatenate([yv.real, yv.imag[free]])
    assert np.abs(Mr-Mr.T).max() < 1e-12, 'not symmetric'
    return Mr


def real_forms(kind, A1, A2, shells, delta, nups):
    cl = L.LatticeCluster(kind, A1, A2); model = xxz(cl, shells, delta); worst = 0.0; nb = nd = nno = rows = tot = 0; t0 = time.perf_counter()
    for nup in nups:
        for k, ir, fl, pops, mult in hs.sectors(cl, nup, cl.N-nup):
            g = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops, real_form=True)
            if g.real:
                continue
            s = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops, stored=0)
            if not g.antiunitary:                                 # no lattice operation conjugates the character: nothing changes
                nno += 1; assert g.dim == s.dim; continue
            assert g.levels == s.dim, (kind, nup, k, ir, fl, g.dim, g.selfconjugate, s.dim)
            if s.dim == 0:
                continue
            nb += 1; rows += g.dim; tot += s.dim
            if s.dim <= 200:
                d = float(np.abs(np.linalg.eigvalsh(dense_real(g))-np.linalg.eigvalsh(dense(s))).max()); nd += 1
            else:
                d = float(np.abs(np.array(g.ground_energy(tol=1e-13, nev=3)[0])-np.array(s.ground_energy(tol=1e-13, nev=3)[0])).max())
            worst = max(worst, d); assert d < 1e-9, (kind, A1, A2, nup, k, ir, fl, g.dim, s.dim, d)
    print(f'  real form, {kind} {A1},{A2}, {cl.N} sites, shells {shells}, delta {delta}: {nb} complex blocks ({nd} with the whole spectrum), levels against the complex '
          f'block {worst:.1e}; {rows:,d} rows for {tot:,d} states; {nno} complex blocks without a real form; {time.perf_counter()-t0:.0f} s', flush=True)


def compare(kind, A1, A2, shells, delta=1.0, nups=None, maxdim=40000):
    cl = L.LatticeCluster(kind, A1, A2); N = cl.N; model = xxz(cl, shells, delta); worst = 0.0; nb = nd = 0; p = None; t0 = time.perf_counter()
    for nup in (nups if nups is not None else range((N+1)//2, N+1)):
        tot = 0
        for k, ir, fl, pops, mult in hs.sectors(cl, nup, N-nup):
            s = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops, stored=0)
            if s.dim == 0:
                try:
                    g = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops); assert g.dim == 0
                except ValueError:
                    pass
                continue
            g = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops); p = g.p
            assert g.dim == s.dim, (kind, nup, k, ir, fl, g.dim, s.dim)
            tot += g.dim*mult; nb += 1
            if g.dim > maxdim:
                continue
            if g.dim <= 200:
                Hg = dense(g); assert np.abs(Hg-Hg.conj().T).max() < 1e-12, 'not Hermitian'
                d = float(np.abs(np.linalg.eigvalsh(Hg)-np.linalg.eigvalsh(dense(s))).max()); nd += 1
            else:
                d = abs(g.ground_energy(tol=1e-13)[0]-s.ground_energy(tol=1e-13)[0])
            worst = max(worst, d)
            assert d < 1e-9, (kind, A1, A2, nup, k, ir, fl, g.dim, d)
    print(f'  {kind} {A1},{A2}, {N} sites, shells {shells}, delta {delta}: {p} parts, {nb} blocks ({nd} dense), largest difference {worst:.1e}; '
          f'{time.perf_counter()-t0:.0f} s', flush=True)


print(f'layout engine against the sub engine ({device})')
compare('kagome', (2, 0), (0, 2), (1.0, 0.3))
compare('kagome', (2, 0), (0, 2), (1.0, 0.0, 0.25), delta=0.7)                 # third shell: bonds inside one sublattice; XXZ
compare('kagome', (3, 0), (0, 2), (1.0, -0.2), nups=None if not quick else (9, 12))
compare('triangular', (3, 0), (0, 3), (1.0, 0.15))                             # J2 on the triangular lattice joins sites of one class
compare('triangular', (2, 2), (-2, 4), (1.0, 0.1), delta=1.3)
compare('square', (4, 0), (0, 4), (1.0, 0.5))
compare('square', (4, 2), (-2, 4), (1.0, 0.4), nups=(10, 11, 13) if quick else None)
if not quick:
    compare('kagome', (2, 2), (-2, 2), (1.0, 0.3), nups=(12, 13, 16))
    compare('triangular', (3, 3), (-3, 6), (1.0, 0.1), nups=(18, 21))
    compare('square', (4, 4), (-4, 4), (1.0, 0.5), nups=(22, 25), maxdim=600000)

# several levels, retune, operator, batched on one block
cl = L.LatticeCluster('kagome', (3, 0), (0, 2)); N = cl.N; m1 = xxz(cl, (1.0, 0.2)); nup = 9
k, ir, fl, pops, mult = hs.sectors(cl, nup, N-nup)[0]
g = edc_glayout.LayoutEngine(m1, nup, cl, k, ir, fl, device=device, point_ops=pops)
s = edc_sub.SubEngine(m1, nup, cl, k, ir, fl, device=device, point_ops=pops, stored=0)
lg, ls = g.ground_energy(tol=1e-12, nev=4)[0], s.ground_energy(tol=1e-12, nev=4)[0]
assert np.abs(np.array(lg)-np.array(ls)).max() < 1e-9, (lg, ls)
m2 = xxz(cl, (1.0, -0.1)); g.retune(m2); s2 = edc_sub.SubEngine(m2, nup, cl, k, ir, fl, device=device, point_ops=pops, stored=0)
Eg, Es = g.ground_energy(tol=1e-13)[0], s2.ground_energy(tol=1e-13)[0]; assert abs(Eg-Es) < 1e-10, (Eg, Es)
psi_g, _, res = hs.ground_state_vector(g); psi_s, _, _ = hs.ground_state_vector(s2); assert res < 1e-5, res
Q = em.reciprocal(cl)[0]*0.0
for Qv in ([0.0, 0.0], list(2*np.pi*np.linalg.inv(cl.M.astype(float)).T @ np.array([1.0, 0.0]))):
    if em.compatible(cl, np.array(Qv)):
        a, b = em.structure_factor(g, psi_g, cl, np.array(Qv))['S'], em.structure_factor(s2, psi_s, cl, np.array(Qv))['S']
        assert abs(a-b) < 1e-7, (Qv, a, b)
xp = g.xp; X = xp.asarray(np.random.default_rng(1).standard_normal((g.dim, 3)).astype(g.dtype)); Y = xp.zeros_like(X); g.batched(3)(X, Y)
y1 = xp.zeros(g.dim, g.dtype); g.matvec(xp.ascontiguousarray(X[:, 1]), y1); assert float(abs(Y[:, 1]-y1).max()) < 1e-13
print('  several levels, retune, structure factor, batched: ok')
# complex blocks in their real form
real_forms('kagome', (2, 0), (0, 2), (1.0, 0.3), 0.8, (6, 7, 8))
real_forms('triangular', (3, 0), (0, 3), (1.0, 0.15), 1.0, (5, 6))
real_forms('triangular', (2, 2), (-2, 4), (1.0, 0.1), 1.3, (6, 7))
real_forms('square', (4, 0), (0, 4), (1.0, 0.5), 1.0, (8, 11) if quick else (8, 9, 11))
real_forms('kagome', (3, 0), (0, 2), (1.0, -0.2), 1.0, (9, 13) if quick else (9, 12, 13))
real_forms('square', (4, 2), (-2, 4), (1.0, 0.4), 0.7, (10, 15))
cl = L.LatticeCluster('kagome', (3, 0), (0, 2)); m1 = xxz(cl, (1.0, 0.2)); nup = 9
k, ir, fl, pops, mult = next(t for t in hs.sectors(cl, nup, cl.N-nup) if abs(t[0][0]) > 0.1)          # a complex block
g = edc_glayout.LayoutEngine(m1, nup, cl, k, ir, fl, device=device, point_ops=pops, real_form=True); assert g.antiunitary
s = edc_sub.SubEngine(m1, nup, cl, k, ir, fl, device=device, point_ops=pops, stored=0)
Es = s.ground_energy(tol=1e-13)[0]; Eg = g.ground_energy(tol=1e-13)[0]; psi, Er, res = hs.ground_state_vector(g)
assert abs(Eg-Es) < 1e-10 and abs(Er-Es) < 1e-10 and res < 1e-5 and abs(g.rayleigh(psi)-Es) < 1e-10, (Eg-Es, Er-Es, res)
g4 = edc_glayout.LayoutEngine(m1, nup, cl, k, ir, fl, device=device, point_ops=pops, real_form=True, precision='fp32'); g4.ground_energy(tol=1e-12)
psi4, Er4, res4 = hs.ground_state_vector(g4); assert abs(Er4-Es) < 1e-9, Er4-Es
print(f'  real form: vector of the lowest level, its energy without a second vector, single precision ({Er4-Es:+.1e}): ok')
# single-precision vectors, sums in double
w32 = [0.0, 0.0, 0.0, 0.0]
for kind, A1, A2, sh, nup in (('kagome', (3, 0), (0, 2), (1.0, 0.3), 10), ('triangular', (2, 2), (-2, 4), (1.0, 0.1), 7), ('square', (4, 2), (-2, 4), (1.0, 0.5), 10)):
    cl = L.LatticeCluster(kind, A1, A2); m = xxz(cl, sh, 0.8)
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, cl.N-nup):
        g8 = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device=device, point_ops=pops)
        if g8.dim == 0:
            continue
        g4 = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device=device, point_ops=pops, precision='fp32'); assert g4.dim == g8.dim and g4.fp32
        rng = np.random.default_rng(5); x = rng.standard_normal(g8.dim).astype(g8.dtype)
        if not g8.real:
            x = x + 1j*rng.standard_normal(g8.dim)
        x4 = xp.asarray(x.astype(g4.dtype)); x8 = x4.astype(g8.dtype); y8 = xp.zeros_like(x8); y4 = xp.zeros_like(x4); g8.matvec(x8, y8); g4.matvec(x4, y4)
        w32[0] = max(w32[0], float(abs(y4-y8).max()/abs(y8).max()))                 # only the result is rounded
        E8 = float(xp.vdot(x8, y8).real); e8, n8 = g8.expectation(x8); e4, n4 = g4.expectation(x4)
        w32[1] = max(w32[1], abs(e8-E8)/n8, abs(e4-E8)/n8, abs(n4-n8)/n8); assert abs(g8.rayleigh(x8)-E8/n8) < 1e-12
        if g8.dim > 400:
            E0 = g8.ground_energy(tol=1e-13)[0]; E4 = g4.ground_energy(tol=1e-12)[0]; psi, Er, res = hs.ground_state_vector(g4)
            assert psi.dtype == g4.dtype; w32[2] = max(w32[2], abs(E4-E0)); w32[3] = max(w32[3], abs(Er-E0))
assert w32[0] < 1e-6 and w32[1] < 1e-13 and w32[2] < 1e-5 and w32[3] < 1e-9, w32
print(f'  single-precision vectors: product against double {w32[0]:.1e} (relative), <x|H|x> without a second vector {w32[1]:.1e}, '
      f'Ritz value of a run off by {w32[2]:.1e}, energy of its vector summed in double off by {w32[3]:.1e}')
if device == 'gpu':                                                # the fold computed in the kernel against the fold through tables
    worst = worst32 = worstE = worstR = worstR32 = worstU = 0.0; nreal = 0
    for kind, A1, A2, sh, nup in (('kagome', (3, 0), (0, 2), (1.0, 0.3), 9), ('kagome', (2, 2), (-2, 2), (1.0, 0.2), 13), ('triangular', (2, 2), (-2, 4), (1.0, 0.1), 6),
                                  ('square', (4, 2), (-2, 4), (1.0, 0.5), 10), ('square', (4, 0), (0, 4), (1.0, 0.5), 9)):
        cl = L.LatticeCluster(kind, A1, A2); m = xxz(cl, sh, 0.8)
        for k, ir, fl, pops, mult in hs.sectors(cl, nup, cl.N-nup):
            ga = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, fold='fly')
            if ga.dim == 0:
                continue
            gb = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, fold='table'); assert ga.dim == gb.dim
            x = xp.asarray(np.random.default_rng(3).standard_normal(ga.dim).astype(ga.dtype)); ya = xp.zeros_like(x); yb = xp.zeros_like(x)
            if not ga.real:
                x = x + 1j*xp.asarray(np.random.default_rng(4).standard_normal(ga.dim))
            ga.matvec(x, ya); gb.matvec(x, yb); worst = max(worst, float(abs(ya-yb).max()))
            gb.pair_unroll = False; yg = xp.zeros_like(x); gb.matvec(x, yg); gb.pair_unroll = True   # generic pair kernel
            worstU = max(worstU, float(abs(yg-yb).max()))
            gc = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, fold='scatter'); yc = xp.zeros_like(x)
            gc.matvec(x, yc); worst = max(worst, float(abs(yc-yb).max()))
            gd = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, expand='fly', buffer_entries=3000); assert gd.dim == gb.dim
            yd = xp.zeros_like(x); gd.matvec(x, yd)
            # the two bases hold the same representatives in the same order (home entries, ascending), so vectors compare directly
            worst = max(worst, float(abs(yd-yb).max()))
            # single precision in every mode: the product to rounding, the energy of the vector to double precision
            x4 = x.astype(np.float32 if gb.real else np.complex64); x8 = x4.astype(gb.dtype); gb.matvec(x8, yb); E8 = float(xp.vdot(x8, yb).real); n8 = float(xp.vdot(x8, x8).real)
            for kw in (dict(fold='table'), dict(fold='fly'), dict(fold='scatter'), dict(expand='fly', buffer_entries=3000),
                       dict(expand='fly', buffer_entries=5000, rows64=True)):          # the last: 64-bit row numbers, as for blocks beyond 2^32 rows
                g4 = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision='fp32', **kw); y4 = xp.zeros_like(x4); g4.matvec(x4, y4)
                e4, n4 = g4.expectation(x4)
                worst32 = max(worst32, float(abs(y4-yb).max()/abs(yb).max())); worstE = max(worstE, abs(e4-E8)/n8, abs(n4-n8)/n8); del g4
            del ga, gb, gc, gd
            # the real form of a complex block in every form of the product and both precisions, against its table form
            gr = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, real_form=True)
            if gr.antiunitary and gr.dim:
                rng = np.random.default_rng(6); xr = gr.project(xp.asarray(rng.standard_normal(gr.dim)+1j*rng.standard_normal(gr.dim))); yr = xp.zeros_like(xr)
                x4 = xr.astype(np.complex64); x8 = x4.astype(np.complex128); y8 = xp.zeros_like(x8); gr.matvec(xr, yr); gr.matvec(x8, y8)
                Er = float(xp.vdot(xr, yr).real); E8 = float(xp.vdot(x8, y8).real); nr = float(xp.vdot(xr, xr).real); nreal += 1
                for kw in (dict(fold='fly'), dict(fold='scatter'), dict(expand='fly', buffer_entries=3000), dict(expand='fly', buffer_entries=5000, rows64=True)):
                    g2 = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, real_form=True, **kw); assert g2.dim == gr.dim and g2.levels == gr.levels
                    y2 = xp.zeros_like(xr); g2.matvec(xr, y2); e2, n2 = g2.expectation(xr); worstR = max(worstR, float(abs(y2-yr).max()), abs(e2-Er)/nr); del g2
                    g2 = edc_glayout.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, real_form=True, precision='fp32', **kw)
                    y2 = xp.zeros_like(x4); g2.matvec(x4, y2); e2, n2 = g2.expectation(x4)
                    worstR32 = max(worstR32, float(abs(y2-y8).max()/abs(y8).max())); worstR = max(worstR, abs(e2-E8)/nr); del g2
            del gr
    assert worst < 1e-12 and worst32 < 1e-6 and worstE < 1e-13 and worstU < 1e-12, (worst, worst32, worstE, worstU)
    print(f'  pair kernel with the bond loop unrolled against the generic one: {worstU:.1e}')
    assert nreal > 0 and worstR < 1e-12 and worstR32 < 1e-6, (nreal, worstR, worstR32)
    print(f'  real form of {nreal} complex blocks: the other forms of the product against the table form {worstR:.1e} (products and <x|H|x>), single precision {worstR32:.1e}')
    print(f'  fold in the kernel, fold from the layout side and no tables at all against the table form, five clusters, every block of one sector: {worst:.1e}; '
          f'the same forms with single-precision vectors (and 64-bit row numbers): product {worst32:.1e} (relative), <x|H|x> {worstE:.1e}')
print('test_glayout: ok')
