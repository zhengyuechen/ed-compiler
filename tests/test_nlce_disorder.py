#!/usr/bin/env python3
"""src/edc/nlce.py, bond disorder in the up-triangle expansion (run_disorder, disorder_weights): sigma = 0 gives the clean
expansion at every order (< 1e-11); per draw, the weight of every graph of orders 1-3 equals an independent Python
inclusion-exclusion over its connected triangle subsets with dense spectra and the same bond values (< 1e-11); the
partial sums are the lattice-constant sums of those weights averaged over the same draws; the high-temperature limit
C T^2 -> 3 (1 + 2 alpha^2)(1 + sigma^2)/16 per site holds at every order >= 1 (Gauss-Legendre makes order 1 exact).
CPU, under a minute."""
import os, sys, math, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import edc.nlce as N

quiet = lambda *a: None
alpha = 0.595; T = np.geomspace(0.05, 10, 13); h = np.array([0.0, 0.7, 2.0])
# sigma = 0: the clean expansion
clean, _ = N.run(5, alpha, T, h, log=quiet, cache=False, kind='triangle')
D = N.run_disorder(5, alpha, [0.0], T, h, draws={2: 3, 3: 3, 4: 2, 5: 2}, log=quiet, cache=False)
for q, k in enumerate(('C', 'S', 'm', 'chi')):
    a, b = D['mean'][0, :, q], np.array(clean[k]); assert a.shape == b.shape
    d = float(np.abs(a - b).max()/max(1.0, np.abs(b).max())); assert d < 1e-11, (k, d)
    assert np.abs(D['se'][0, :, q]).max() < 1e-11
print('disorder NLCE, sigma 0: equal to the clean up-triangle expansion through order 5')

# per draw: independent inclusion-exclusion with dense spectra
X = N.expansion(3, cache=False, log=quiet, kind='triangle'); sig = [0.1, 0.3]
Ps = N.props({-0.5: np.zeros(1), 0.5: np.zeros(1)}, T, h)
def ref_weight(u, w):
    tri = N._graph_triangles(X, u); e = np.asarray(X['edges'][2*X['eoff'][u]:2*X['eoff'][u+1]]).reshape(-1, 2); n = len(tri)
    W = {}
    for r in range(1, n + 1):
        for sub in itertools.combinations(range(n), r):
            comp = {sub[0]}; grow = True
            while grow:
                grow = False
                for k in sub:
                    if k not in comp and any(set(tri[k]) & set(tri[c]) for c in comp):
                        comp.add(k); grow = True
            if len(comp) < r:
                continue
            sites = sorted({v for k in sub for v in tri[k]}); loc = {v: i for i, v in enumerate(sites)}
            B = [(loc[int(e[3*k+j][0])], loc[int(e[3*k+j][1])]) for k in sub for j in range(3)]
            wb = [w[3*k+j] for k in sub for j in range(3)]
            val = N.props(N.spectra(len(sites), B, alpha, w=wb), T, h) - len(sites)*Ps
            for s2 in W:
                if set(s2) < set(sub):
                    val = val - W[s2]
            W[sub] = val
    return N._quantities(W[tuple(range(n))], T)
worst = 0.0
for u in range(1, len(X['order'])):
    U = np.random.default_rng(7 + u).uniform(-1, 1, (3, 3*int(X['order'][u])))
    got = N.disorder_weights(X, u, alpha, sig, T, h, U)
    for si, s in enumerate(sig):
        for d in range(len(U)):
            ref = ref_weight(u, 1 + math.sqrt(3)*s*U[d])
            worst = max(worst, float(np.abs(got[si, d] - ref).max()/max(1.0, np.abs(ref).max())))
assert worst < 1e-11, worst
print(f'disorder weights of every graph through order 3 (two sigmas, three draws) vs dense inclusion-exclusion: {worst:.1e}')

# partial sums = sum_g L(g) <W(g)> over the same draws (antithetic), and the high-temperature limit
D3 = N.run_disorder(3, alpha, sig, T, h, draws={2: 4, 3: 4}, log=quiet, cache=False)
for u in range(1, len(X['order'])):
    n = int(X['order'][u])
    if n == 1:
        continue
    U = np.random.default_rng([20261208, n, u]).uniform(-1, 1, (4, 3*n))
    Wd = 0.5*(N.disorder_weights(X, u, alpha, sig, T, h, U) + N.disorder_weights(X, u, alpha, sig, T, h, -U))
    assert np.abs(Wd.mean(axis=1) - D3['graph_mean'][u]).max() < 1e-12
Thi = np.array([1e4]); Dh = N.run_disorder(3, alpha, sig, Thi, np.array([0.0]), draws={2: 8, 3: 8}, log=quiet, cache=False)
for si, s in enumerate(sig):
    target = 3*(1 + 2*alpha**2)*(1 + s*s)/16
    ct2 = Dh['mean'][si, 1:, 0, 0, 0]*1e8
    assert np.all(np.abs(ct2/target - 1) < 1e-3), (s, ct2, target)
    assert abs(Dh['mean'][si, 3, 1, 0, 0] - math.log(2)) < 1e-6
print('disorder NLCE: partial sums from the per-graph draw averages; C T^2 -> 3(1+2a^2)(1+sigma^2)/16 at orders 1-3')
# restartable: running sums per graph in a store, interrupted by a deadline, continued; equal to one uninterrupted run
import tempfile, time
with tempfile.TemporaryDirectory() as td:
    kw = dict(draws={2: 5, 3: 5}, log=quiet, cache=False, chunk=2)
    assert N.run_disorder(3, alpha, sig, T, h, store=td, deadline=time.time() - 1, **kw) is None
    R1 = N.run_disorder(3, alpha, sig, T, h, store=td, **kw); R0 = N.run_disorder(3, alpha, sig, T, h, **kw)
    assert np.abs(R1['mean'] - R0['mean']).max() < 1e-12 and np.abs(R1['se'] - R0['se']).max() < 1e-12
with tempfile.TemporaryDirectory() as td:                       # two parts at once, then the sum from the store
    for i in range(2):
        assert N.run_disorder(3, alpha, sig, T, h, store=td, part=(i, 2), **kw) is None
    R2 = N.run_disorder(3, alpha, sig, T, h, store=td, deadline=time.time() - 1, **kw)
    assert R2 is not None and np.abs(R2['mean'] - R0['mean']).max() < 1e-12
print('disorder NLCE: interrupted and continued from the store = one run; two parts then the sum = one run')
print('test_nlce_disorder: ok')
