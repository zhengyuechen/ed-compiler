#!/usr/bin/env python3
"""bench/ftlm/thermo_post.py error bars: synthetic FTLM records (random symmetric 'blocks' of a fictitious 12-spin
system, Lanczos chains from random start vectors, one block dense) are post-processed for many independent start-vector
sets; the spread of C over the sets is compared with the typicality estimate (<k>_sigma) and the jackknife (<k>_jack)
(root mean square over 20 sets).  Both must lie within a factor 1.6 of the observed spread where it is not negligible.  CPU, ~10 s."""
import os, sys, json, math, tempfile
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'bench', 'ftlm'))
import thermo_post as tp

rng = np.random.default_rng(11)
N = 12
# fictitious sectors: (nup, dimension, multiplicity); sum of mult*dim per nup is C(12, nup)
layout = {6: [(300, 2), (324, 1)], 7: [(396, 2)], 8: [(495, 1)], 9: [(220, 1)], 10: [(66, 1)], 11: [(12, 1)], 12: [(1, 1)]}
spectra = {}
for nup, bl in layout.items():
    assert sum(d*m for d, m in bl) == math.comb(N, nup), nup
    for bi, (d, m) in enumerate(bl):
        A = rng.standard_normal((d, d)); H = (A + A.T)/math.sqrt(8*d) + 0.05*(nup - 6)**2 + 0.02*bi
        spectra[(nup, bi)] = H


def lanczos(H, v, nl):
    v = v/np.linalg.norm(v); vp = np.zeros_like(v); A, B = [], []; b = 0.0
    for _ in range(nl):
        u = H @ v - b*vp; a = v @ u; u -= a*v; b = np.linalg.norm(u); A.append(a); B.append(b)
        vp, v = v, u/b
    return A, B


def records(seed, R=6, nl=40):
    g = np.random.default_rng(seed); out = []
    for (nup, bi), H in spectra.items():
        d, m = layout[nup][bi]; r = dict(nup=nup, block=bi, dim=d, mult=m, N=N, J=[1.0], real=True)
        if d <= 20:
            r['eigs'] = np.linalg.eigvalsh(H).tolist()
        else:
            ch = [lanczos(H, g.standard_normal(d), nl) for _ in range(R)]
            r['R'] = R; r['alphas'] = [c[0] for c in ch]; r['betas'] = [c[1] for c in ch]
        out.append(r)
    return out


T = np.array([0.05, 0.1, 0.2, 0.4]); hs = (0.0, 0.3)
tmp = tempfile.mkdtemp()
vals = {h: [] for h in hs}; est = {h: ([], []) for h in hs}
for s in range(120):
    path = os.path.join(tmp, f'r{s}.jsonl')
    with open(path, 'w') as f:
        for r in records(1000 + s):
            f.write(json.dumps(r) + '\n')
    dat = tp.load([path])
    for h in hs:
        vals[h].append(dat.thermo(T, h)[0]['C'])
    if s < 20:
        for h in hs:
            est[h][0].append(dat.thermo_err(T, h)['C']**2); est[h][1].append(dat.thermo_jack(T, h)['C']**2)
for h in hs:
    spread = np.std(vals[h], axis=0, ddof=1); typ, jack = (np.sqrt(np.mean(x, axis=0)) for x in est[h])
    for i, t in enumerate(T):
        print(f'h {h} T {t}: spread of C over 120 sets {spread[i]:.2e}, typicality {typ[i]:.2e}, jackknife {jack[i]:.2e}')
        if spread[i] > 1e-6:
            assert 1/1.6 < typ[i]/spread[i] < 1.6, (h, t, typ[i], spread[i])
            assert 1/1.6 < jack[i]/spread[i] < 1.6, (h, t, jack[i], spread[i])
print('test_thermo_errors: ok')
