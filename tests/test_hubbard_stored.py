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
print('test_hubbard_stored: all checks passed')
