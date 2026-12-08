#!/usr/bin/env python3
"""src/edc/nlce.py: cluster counts of the triangular lattice (free and fixed polyhexes) from the reference and the native
enumeration; graph counts (non-isomorphic bond graphs) per order; the canonical graph code under relabelling, with edge
colours; the high-temperature limits C T^2 -> 3 (1 + 2 alpha^2) / 16 per site and S -> ln 2, M = 0 at zero field;
order-1 and order-2 sums against closed forms (a free spin; one bond); the expansion over graphs with integer
coefficients against the direct per-cluster reference through order 7 (every order, C, S, m, chi on a T x h grid); the
up-triangle expansion: graph counts of Rigol, Bryant and Singh (2007) Table VI, lattice constants, the direct
implementation through order 4, high-temperature limits; the twin-pair reduction (spectra of every graph through order
4, moments through order 5); the automorphism blocks (Z2^r x spin flip) against the whole graphs (order 5) and against
the sub-problems without the group (order 6), also with the two-stage eigensolver for every block.
CPU, under a minute."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import edc.nlce as N

quiet = lambda *a: None

C = N.clusters(8)
geo = [len(C[n]) for n in range(1, 9)]; fixed = [sum(C[n].values()) for n in range(1, 9)]
assert geo[:6] == [1, 1, 3, 7, 22, 82], geo
assert fixed[:6] == [1, 3, 11, 44, 186, 814], fixed
X = N.expansion(9, cache=False, log=quiet)
assert X['geometric'][:8].tolist() == geo, (X['geometric'], geo)
Ls = [int(X['L'][X['order'] == n].sum()) for n in range(1, 9)]
assert Ls == fixed, (Ls, fixed)
assert X['topological'][5:9].tolist() == [22, 54, 156, 457], X['topological']
print(f'clusters per order {X["geometric"].tolist()}, graphs {X["topological"].tolist()}')

# canonical codes: equal under relabelling (with colours), different for non-isomorphic graphs
rng = np.random.default_rng(5)
for n, E in ((6, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]),
             (7, [(0, k) for k in range(1, 7)] + [(k, k % 6 + 1) for k in range(1, 7)])):
    col = [1 + (i % 2) for i in range(len(E))]
    ref1 = N.canon_code(n, E); ref2 = N.canon_code(n, E, col, 2)
    for _ in range(20):
        p = rng.permutation(n); Ep = [(int(p[a]), int(p[b])) for a, b in E]; o = rng.permutation(len(E))
        assert N.canon_code(n, [Ep[i] for i in o]) == ref1
        assert N.canon_code(n, [Ep[i] for i in o], [col[i] for i in o], 2) == ref2
    assert ref1 != ref2
assert N.canon_code(4, [(0, 1), (1, 2), (2, 3)]) != N.canon_code(4, [(0, 1), (0, 2), (0, 3)])
assert N.canon_code(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]) != N.canon_code(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])

alpha = 0.6
T = np.array([1e4, 1e5]); h = np.array([0.0])
res, _ = N.run(5, alpha, T, h, log=quiet, cache=False)
ct2 = res['C'][-1][:, 0] * T ** 2
assert np.allclose(ct2, 3 * (1 + 2 * alpha ** 2) / 16, rtol=1e-3), ct2
assert np.allclose(res['S'][-1][:, 0], math.log(2), atol=1e-8), res['S'][-1][:, 0]
assert np.allclose(res['m'][-1][:, 0], 0.0, atol=1e-12)

# order 1: a free spin in a field, m = tanh(h / 2T); order 2 adds 3 bonds per site
T = np.array([0.7]); h = np.array([0.9])
res, _ = N.run(2, alpha, T, h, log=quiet, cache=False)
assert abs(res['m'][0][0, 0] - math.tanh(0.9 / 1.4)) < 1e-12
lev = np.array([0.25 - 0.9, 0.25 + 0.9, -0.25 + 0.5 * alpha, -0.25 - 0.5 * alpha])   # one bond: M = +1, -1, 0, 0
w = np.exp(-lev / 0.7); lnZ2 = math.log(w.sum())
lnZ1 = math.log(2 * math.cosh(0.45 / 0.7))
S2 = lnZ1 + 3 * (lnZ2 - 2 * lnZ1)                                    # ln Z per site through order 2
E2 = (w * lev).sum() / w.sum(); E1 = -0.45 * math.tanh(0.45 / 0.7)
assert abs(res['S'][1][0, 0] - (S2 + (E1 + 3 * (E2 - 2 * E1)) / 0.7)) < 1e-10

# graphs with integer coefficients against the direct expansion, every order through 7
T = np.geomspace(0.2, 20, 9); h = np.array([0.0, 0.7, 3.0])
for alpha in (0.595, 1.0):
    fast, cf = N.run(7, alpha, T, h, log=quiet, cache=False)
    ref, cr = N.run_reference(7, alpha, T, h, log=quiet)
    assert cf == cr, (cf, cr)
    for k in ('C', 'S', 'm', 'chi'):
        a, b = np.array(fast[k]), np.array(ref[k])
        d = np.abs(a - b).max() / max(1.0, np.abs(b).max())
        assert d < 1e-10, (alpha, k, d)
    print(f'alpha {alpha}: orders 1-7 against the direct expansion, largest difference '
          f'{max(np.abs(np.array(fast[k]) - np.array(ref[k])).max() for k in fast):.1e}')
# up-triangle expansion: graph counts (Rigol, Bryant and Singh 2007, Table VI), lattice constants per site (the corners
# of up-triangles are the sites of a triangular lattice), against the direct implementation through order 4
XT = N.expansion(8, cache=False, log=quiet, kind='triangle')
assert XT['topological'].tolist() == [1, 1, 1, 3, 5, 12, 35, 98, 299], XT['topological']
LsT = [int(XT['L'][XT['order'] == n].sum()) for n in range(0, 9)]
assert LsT == [1, 1, 3, 11, 44, 186, 814, 3652, 16689], LsT
print(f'triangle clusters per order {XT["geometric"].tolist()}, graphs {XT["topological"].tolist()}')
T = np.geomspace(0.2, 20, 9); h = np.array([0.0, 0.7, 3.0])
for alpha in (0.595, 1.0):
    fast, cf = N.run(4, alpha, T, h, log=quiet, cache=False, kind='triangle')
    ref, cr = N.run_reference_triangle(4, alpha, T, h, log=quiet)
    assert cf == cr, (cf, cr)
    for k in ('C', 'S', 'm', 'chi'):
        a, b = np.array(fast[k]), np.array(ref[k]); assert a.shape == b.shape == (5, len(T), len(h))
        d = np.abs(a - b).max()/max(1.0, np.abs(b).max())
        assert d < 1e-10, ('triangle', alpha, k, d)
    print(f'triangle expansion, alpha {alpha}: orders 0-4 against the direct expansion, largest difference '
          f'{max(np.abs(np.array(fast[k]) - np.array(ref[k])).max() for k in fast):.1e}')
# twin-pair reduction: every graph's spectrum (orders <= 4) is the union of its sub-problems' spectra; the C blocks
# give the same moments as the whole graphs through order 5
for alpha in (0.595, 1.0):
    worst = 0.0
    for u in range(len(XT['order'])):
        if XT['order'][u] > 4:
            continue
        n = int(XT['nsites'][u]); B = [tuple(int(v) for v in b) for b in XT['edges'][2*XT['eoff'][u]:2*XT['eoff'][u+1]].reshape(-1, 2)]
        full = {int(round(2*M)): np.sort(v) for M, v in N.spectra(n, B, alpha).items()}
        red = {}
        for dims, bonds, D, c in N.twin_problems(XT, u, alpha):
            for m2, ev in N._mixed_spectrum(dims, bonds, D, c, alpha).items():
                red.setdefault(m2, []).append(ev)
        for m2 in full:
            r = np.sort(np.concatenate(red[m2])); assert len(r) == len(full[m2]), (u, m2)
            worst = max(worst, float(np.abs(r - full[m2]).max()))
    assert worst < 1e-12, (alpha, worst)
    X5 = N.expansion(5, cache=False, log=quiet, kind='triangle'); Tm = np.geomspace(0.05, 10, 13)
    a = N.graph_moments(X5, Tm, alpha, kind='triangle', reduce=True, log=quiet); b = N.graph_moments(X5, Tm, alpha, kind='triangle', reduce=False, log=quiet)
    d = max(float(np.abs(a[..., k] - b[..., k]).max()/max(1.0, np.abs(b[..., k]).max())) for k in range(3))
    assert d < 1e-11, (alpha, d)
    print(f'twin pairs, alpha {alpha}: spectra of every graph of orders <= 4 equal to {worst:.1e}; moments of orders <= 5 against whole graphs {d:.1e}')
    # automorphism blocks (Z2^r x flip) on every sub-problem: same moments as the whole graphs (order 5) and as the
    # sub-problems without the group (order 6)
    c = N.graph_moments(X5, Tm, alpha, kind='triangle', reduce=True, log=quiet, sym_min=0)
    d5 = max(float(np.abs(c[..., k] - b[..., k]).max()/max(1.0, np.abs(b[..., k]).max())) for k in range(3))
    X6 = N.expansion(6, cache=False, log=quiet, kind='triangle')
    e = N.graph_moments(X6, Tm, alpha, kind='triangle', reduce=True, log=quiet, sym_min=0)
    f = N.graph_moments(X6, Tm, alpha, kind='triangle', reduce=True, log=quiet, symmetry=False)
    d6 = max(float(np.abs(e[..., k] - f[..., k]).max()/max(1.0, np.abs(f[..., k]).max())) for k in range(3))
    os.environ['EDC_NLCE_2STAGE'] = '1'                      # every block through the two-stage eigensolver
    g = N.graph_moments(X6, Tm, alpha, kind='triangle', reduce=True, log=quiet, sym_min=0)
    del os.environ['EDC_NLCE_2STAGE']
    d2 = max(float(np.abs(g[..., k] - f[..., k]).max()/max(1.0, np.abs(f[..., k]).max())) for k in range(3))
    assert d5 < 1e-11 and d6 < 1e-11 and d2 < 1e-11, (alpha, d5, d6, d2)
    print(f'automorphism blocks, alpha {alpha}: order 5 against whole graphs {d5:.1e}, order 6 against no group {d6:.1e}, '
          f'two-stage eigensolver {d2:.1e}')
res, _ = N.run(5, 0.6, np.array([1e4, 1e5]), np.array([0.0]), log=quiet, cache=False, kind='triangle')
assert np.allclose(res['S'][-1][:, 0], math.log(2), atol=1e-8) and np.allclose(res['C'][-1][:, 0]*np.array([1e4, 1e5])**2, 3*(1 + 2*0.36)/16, rtol=1e-3)
print('test_nlce: ok')
