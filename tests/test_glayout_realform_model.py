#!/usr/bin/env python3
"""The real form of the layout engine must take only an operation that keeps the model.  Breathing kagome (J_up inside a
unit cell, J_down between cells) on the 18-site torus (3,0),(0,2) keeps the translations but not the inversion R3; before
2026-11-29 real_form=True took R3 and every complex block came out wrong (E = -101.8 instead of -6.30).  Now: no
conjugating operation (complex rows), every block equal to SubEngine; a group that the model does not keep is refused;
and for the uniform model the inversion, outside point_ops = ['E'] but a symmetry, is still taken (legal real form)."""
import numpy as np
import edc, edc.lattice.clusters as L, edc.ed.glayout as edc_glayout, edc.ed.sub as edc_sub

cl = L.LatticeCluster('kagome', (3, 0), (0, 2)); N = cl.N
m = edc.SpinHalfModel(N)
for a, b in cl.bonds(1):
    m.heisenberg(a, b, 1.0 if (a % cl.Nc) == (b % cl.Nc) else 0.6)
allowed = [o for o in cl.point_ops() if edc_glayout.model_invariant(m, cl.point_perm(o))]
assert allowed == ['E'], allowed
worst = 0.0; ncomplex = 0
for k in cl.momenta():
    for ir in cl.irrep_table(k, allowed):
        g = edc_glayout.LayoutEngine(m, N // 2, cl, k, ir, 0, device='cpu', point_ops=allowed, real_form=True)
        assert g.conjugating is None, g.conjugating
        s = edc_sub.SubEngine(m, N // 2, cl, k, ir, 0, device='cpu', point_ops=allowed, stored=0)
        eg = float(np.ravel(g.ground_energy())[0]); es = float(np.ravel(s.ground_energy())[0])
        worst = max(worst, abs(eg - es)); ncomplex += not g.real
assert worst < 1e-9 and ncomplex == 4, (worst, ncomplex)
try:
    edc_glayout.LayoutEngine(m, N // 2, cl, cl.momenta()[0], 'X0', 0, device='cpu', point_ops=['E', 'R3'])
    raise SystemExit('a group the model does not keep was accepted')
except AssertionError as e:
    assert 'not invariant' in str(e), e
# positive case: the uniform model keeps the inversion R3, which lies outside point_ops = ['E'] but may still be taken
mu = edc.SpinHalfModel(N)
for a, b in cl.bonds(1):
    mu.heisenberg(a, b, 1.0)
worst_u = 0.0; nanti = 0
for k in cl.momenta():
    g = edc_glayout.LayoutEngine(mu, N // 2, cl, k, 'X0', 0, device='cpu', point_ops=['E'], real_form=True)
    s = edc_sub.SubEngine(mu, N // 2, cl, k, 'X0', 0, device='cpu', point_ops=['E'], stored=0)
    nanti += g.antiunitary
    worst_u = max(worst_u, abs(float(np.ravel(g.ground_energy())[0]) - float(np.ravel(s.ground_energy())[0])))
assert nanti == 4 and worst_u < 1e-9, (nanti, worst_u)
print(f'test_glayout_realform_model: breathing kagome 18, no conjugating operation taken, {ncomplex} complex blocks, '
      f'layout = SubEngine to {worst:.1e}; group with R3 refused; uniform model: R3 taken outside point_ops in {nanti} blocks, '
      f'layout = SubEngine to {worst_u:.1e}\ntest_glayout_realform_model: ok')
