#!/usr/bin/env python3
"""src/edc_nlce.py: cluster counts of the triangular lattice (free and fixed polyhexes), the high-temperature limits
C T^2 -> 3 (1 + 2 alpha^2) / 16 per site and S -> ln 2, M = 0 at zero field, and order-1 and order-2 sums against closed
forms (a free spin; one bond).  CPU, a few seconds."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import edc_nlce as N

C = N.clusters(6)
assert [len(C[n]) for n in range(1, 7)] == [1, 1, 3, 7, 22, 82], [len(C[n]) for n in range(1, 7)]
assert [sum(C[n].values()) for n in range(1, 7)] == [1, 3, 11, 44, 186, 814], [sum(C[n].values()) for n in range(1, 7)]

alpha = 0.6
T = np.array([1e4, 1e5]); h = np.array([0.0])
res, _ = N.run(5, alpha, T, h, log=lambda *a: None)
ct2 = res['C'][-1][:, 0] * T ** 2
assert np.allclose(ct2, 3 * (1 + 2 * alpha ** 2) / 16, rtol=1e-3), ct2
assert np.allclose(res['S'][-1][:, 0], math.log(2), atol=1e-8), res['S'][-1][:, 0]
assert np.allclose(res['m'][-1][:, 0], 0.0, atol=1e-12)

# order 1: a free spin in a field, m = tanh(h / 2T); order 2 adds 3 bonds per site
T = np.array([0.7]); h = np.array([0.9])
res, _ = N.run(2, alpha, T, h, log=lambda *a: None)
assert abs(res['m'][0][0, 0] - math.tanh(0.9 / 1.4)) < 1e-12
lev = np.array([0.25 - 0.9, 0.25 + 0.9, -0.25 + 0.5 * alpha, -0.25 - 0.5 * alpha])   # one bond: M = +1, -1, 0, 0
w = np.exp(-lev / 0.7); lnZ2 = math.log(w.sum())
lnZ1 = math.log(2 * math.cosh(0.45 / 0.7))
S2 = lnZ1 + 3 * (lnZ2 - 2 * lnZ1)                                    # ln Z per site through order 2
E2 = (w * lev).sum() / w.sum(); E1 = -0.45 * math.tanh(0.45 / 0.7)
assert abs(res['S'][1][0, 0] - (S2 + (E1 + 3 * (E2 - 2 * E1)) / 0.7)) < 1e-10
print('test_nlce: ok')
