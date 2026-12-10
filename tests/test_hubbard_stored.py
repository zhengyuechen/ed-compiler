#!/usr/bin/env python3
"""Stored connections of edc.hubbard.sym: the product from the table equals the on-the-fly product to rounding (same
terms in the same order; bit for bit where the compiler fuses the same multiply-adds), with and without accumulation, in real, complex and spin-flip sectors and with both group
actions (rank table / byte tables); the Lanczos energies are equal; a budget too small leaves the engine on the fly; the CPU default stores."""
import math, os
import numpy as np
import edc.lattice.square as el, edc.hubbard.sym as hs

cases = [((4, 0, 0, 2), 4.0, 4, 4, (0.0, 0.0), 'A1', 0, None), ((4, 0, 0, 2), 4.0, 4, 4, (0.0, 0.0), 'A1', 1, None),
         ((4, 0, 0, 2), 8.0, 3, 4, (0.5, 0.0), 'A1', 0, None), ((4, 0, 0, 2), 4.0, 4, 4, (0.0, 0.0), 'B1', -1, None),
         ((3, 3, -3, 3), 6.0, 3, 4, (0.0, 0.0), 'A1', 0, False), ((3, 0, 0, 3), 4.0, 4, 4, (2/3, 0.0), 'A1', 1, None)]
for a, U, nu, nd, k, ir, fl, tab in cases:
    cl = el.Cluster((a[0], a[1]), (a[2], a[3])); b = hs.hubbard_bonds(cl, 1.0)
    e = hs.HubbardSym(cl, b, U, nu, nd, (k[0]*math.pi, k[1]*math.pi), ir, fl, device='cpu', tab=tab, stored=False)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(e.dim) if e.real else rng.standard_normal(e.dim) + 1j*rng.standard_normal(e.dim)
    z = rng.standard_normal(e.dim).astype(x.dtype)
    y0 = e.matvec(x, np.empty_like(x)).copy(); a0 = z.copy(); e.matvec(x, a0, accumulate=True)
    E0 = e.ground_energy(tol=1e-12)[0]
    assert not e.build_stored(budget=0) and e._st is None
    kinds = []; same = []
    for codes in ('1', '0'):                                   # 2-byte coefficient codes (real, characters +-1) and full values
        os.environ['EDC_HUB_CODES'] = codes
        assert e.build_stored(budget=1e12)
        kinds.append('codes' if len(e._st) == 4 else 'values')
        y1 = e.matvec(x, np.empty_like(x)); a1 = z.copy(); e.matvec(x, a1, accumulate=True)
        E1 = e.ground_energy(tol=1e-12)[0]
        # the same terms in the same order; the compiler may fuse a different multiply-add in the two kernels
        # (-ffp-contract=fast), so the last bit may differ
        tol = 1e-14*max(1.0, float(np.max(np.abs(y0))), float(np.max(np.abs(a0))))
        dev = max(float(np.max(np.abs(y1 - y0))), float(np.max(np.abs(a1 - a0))))
        assert dev <= tol, (a, k, ir, fl, kinds[-1], dev)
        assert abs(E0 - E1) <= 1e-10*max(1.0, abs(E0)), (E0, E1)
        same.append(bool(np.array_equal(y0, y1) and np.array_equal(a0, a1)))
    os.environ.pop('EDC_HUB_CODES')
    assert kinds[1] == 'values' and (kinds[0] == 'codes') == e._codes_ok()
    print(f'{str(a):14s} k/pi {k} {ir} flip {fl:+d} tab {e.tab!s:5s} real {e.real!s:5s} dim {e.dim:7d} nnz/row {e.nnz/e.dim:5.1f}: '
          f'{kinds[0]}/values agree' + (' bit for bit' if all(same) else ' to rounding') + f', E {E1:.12f}')
cl = el.Cluster((4, 0), (0, 2)); e = hs.HubbardSym(cl, hs.hubbard_bonds(cl, 1.0), 4.0, 4, 4)
assert e._st is not None          # stored by default on the CPU

# several amplitudes, correlated hopping, t_c: codes (or values) against the on-the-fly product, and retune
import edc.lattice.clusters as LC, edc.hubbard.emery as em


def stored_vs_fly(e, x):
    y = e._mv_fly(x, np.empty_like(x)).copy(); ys = e.matvec(x, np.empty_like(x))
    return float(np.max(np.abs(ys-y)))/max(1.0, float(np.max(np.abs(y))))


cuo = LC.LatticeCluster('cuo2', (2, 0), (0, 2)); s8 = el.Cluster((2, 2), (-2, 2))
emp = dict(tpd=1.0, tpp=0.5, tpp2=0.15, Ud=6.0, Up=3.0, Delta_pd=3.5, Vpd=0.5)
sb = dict(t=1.0, tp=-0.25, tn=0.54, tnp=0.05, U=8.0, V=0.29, Vud=0.09, tc=0.09)
t4 = [('Emery, 3 hopping amplitudes', cuo, 2, 2, (0.0, 0.0), 'X0', 1, em.emery_model(cuo, **emp), em.emery_model(cuo, **dict(emp, tpd=1.2, tpp=0.45, tpp2=0.1, Ud=7.0))),
      ("t, t', t_n, t'_n, V, V_updn = t_c (6 hopping amplitudes and t_c)", s8, 4, 4, (0.0, 0.0), 'A1', 1, hs.hubbard_model(s8, **sb),
       hs.hubbard_model(s8, **dict(sb, t=1.1, tn=0.5, tnp=0.06, Vud=0.1, tc=0.1, U=9.0))),
      ('the same at complex k (stored values)', s8, 4, 3, (math.pi/2, math.pi/2), 'A1', 0, hs.hubbard_model(s8, **sb),
       hs.hubbard_model(s8, **dict(sb, tn=0.3)))]
for name, cl, nu, nd, k, ir, fl, kw, kw2 in t4:
    e = hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep=ir, flip=fl, stored=False, **kw)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(e.dim) if e.real else rng.standard_normal(e.dim) + 1j*rng.standard_normal(e.dim)
    assert e.build_stored(budget=1e12)
    kind = 'codes' if len(e._st) == 4 else 'values'
    assert (kind == 'codes') == e.real, (name, kind)
    d1 = stored_vs_fly(e, x)
    # retune: hopping values change, amplitude index and sign pattern kept -> only VT recomputed (codes); else rebuilt
    e.retune(**kw2)
    f = hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep=ir, flip=fl, stored=False, **kw2)
    yf = f.matvec(x, np.empty_like(x)); d2 = float(np.max(np.abs(e.matvec(x, np.empty_like(x))-yf)))/max(1.0, float(np.max(np.abs(yf))))
    d3 = stored_vs_fly(e, x)
    vt = getattr(e, 'stored_vt_only', None)
    assert d1 < 1e-13 and d2 < 1e-13 and d3 < 1e-13, (name, d1, d2, d3)
    print(f'T4 {name}: N={cl.N} ({nu},{nd}) dim {e.dim} {kind} ({len(e._amps)} |amplitudes|): stored vs fly {d1:.1e}; '
          f'retune ({"value table only" if vt else "table rebuilt"}) vs new engine {d2:.1e}, stored vs fly {d3:.1e}')
# forced fallback: fewer allowed codes than needed -> full values, same product
e = hs.HubbardSym(s8, nup=4, ndn=4, k=(0.0, 0.0), irrep='A1', flip=1, stored=False, **hs.hubbard_model(s8, **sb))
x = np.random.default_rng(4).standard_normal(e.dim)
lim = hs._CODE_LIMIT
try:
    hs._CODE_LIMIT = 2*len(e._amps)*e._nstc - 1
    assert not e._codes_ok() and e.build_stored(budget=1e12) and len(e._st) == 3
    d4 = stored_vs_fly(e, x)
finally:
    hs._CODE_LIMIT = lim
assert d4 < 1e-13, d4
print(f'T4 codes needed {2*len(e._amps)*e._nstc} > limit: stored full values, stored vs fly {d4:.1e}')
print('test_hubbard_stored: all checks passed')
