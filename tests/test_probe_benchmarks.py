#!/usr/bin/env python3
"""Benchmark numbers of the probe spectra on the 36-site torus (2,2),(-2,4), recomputed from the stored Lanczos
coefficients (tests/data/kagome36-probes/probes_*.json; no engine, a few seconds).

Checked: total weight, lowest level with weight and its share, first level above one per cent, the first Lanczos
coefficients of every probe; the benchmark file agrees with the stored runs; the lowest pole of every probe is the
lowest triplet of its kind known from the level runs; the lowest
pole of kind M B2 is the published spin gap of this cluster (0.164189901, Lauchli, Sudan and Sorensen 2011)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench', 'spectra'))
import numpy as np
import probe_post as pp

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests', 'data', 'kagome36-probes')
E0 = -15.781555118990687
REF = {   # W, (lowest level, share), (first level above 1 %, share, converged), alpha_1 - E0, beta_1
    ('M:B2', 'spin:B2'): dict(W=0.438068949, low=(0.164189902, 6.206982e-02), strong=(0.164190, 0.06207, True), a1=1.000702131, b1=0.889368118),
    ('M:B2', 'chir:B2'): dict(W=0.770179199, low=(0.164189902, 1.579163e-05), strong=(0.208408, 0.03826, True), a1=0.909049558, b1=0.907758476),
    ('G:E2', 'spin:E2'): dict(W=0.500001588, low=(0.173283661, 2.750853e-01), strong=(0.173284, 0.27509, True), a1=0.876750277, b1=0.869509107),
    ('G:A2', 'chir:A2'): dict(W=0.904016951, low=(0.174680855, 2.661872e-03), strong=(0.281877, 0.14820, True), a1=0.818504278, b1=0.843029919),
    ('G:B1', 'chir:B1'): dict(W=0.617978732, low=(0.191011249, 9.402060e-02), strong=(0.191011, 0.09402, True), a1=1.170613293, b1=0.975758972),
    ('M:A1', 'spin:A1'): dict(W=0.188464159, low=(0.183373694, 1.488432e-03), strong=(0.287858, 0.01547, False), a1=1.550698138, b1=0.878724656),
    ('M:B1', 'spin:B1'): dict(W=0.099371358, low=(0.189605023, 3.298301e-05), strong=(0.397580, 0.01231, False), a1=1.470499287, b1=0.776075216),
    ('M:A2', 'chir:A2'): dict(W=0.637213709, low=(0.197144738, 3.834006e-02), strong=(0.197145, 0.03834, True), a1=1.090092449, b1=0.970947154),
}
KNOWN = {'M:B2': 0.16419, 'G:E2': 0.17328, 'G:A2': 0.17468, 'M:A1': 0.18337, 'M:B1': 0.190, 'G:B1': 0.19101, 'M:A2': 0.19714}   # level runs (rung 0)
bench = {(p['kind'], p['probe']): p for p in json.load(open(os.path.join(R, 'benchmarks.json')))['probes']}
seen = set()
for f in ('probes_G.json', 'probes_M_B2.json', 'probes_M_A1B1.json', 'probes_M_A2.json'):
    d = json.load(open(os.path.join(R, f)))
    assert abs(d['E0']-E0) < 1e-9 and d['residual'] < 1e-7
    for p in d['probes']:
        key = (p['kind'], p['probe']); ref = REF[key]; r = pp.describe(d, p); b = bench[key]; seen.add(key)
        assert abs(p['total']-ref['W']) < 1e-8
        assert abs(r['lowest']['energy']-ref['low'][0]) < 2e-9 and abs(r['lowest']['share']/ref['low'][1]-1) < 1e-5 and r['lowest']['converged']
        st = r['first_above_one_per_cent']
        assert abs(st['energy']-ref['strong'][0]) < 1e-6 and abs(st['share']-ref['strong'][1]) < 1e-5 and st['converged'] == ref['strong'][2]
        assert abs(p['alphas'][0]-E0-ref['a1']) < 1e-8 and abs(p['betas'][0]-ref['b1']) < 1e-8
        assert abs(r['lowest']['energy']-KNOWN[p['kind']]) < (6e-4 if p['kind'] == 'M:B1' else 6e-6)
        assert np.allclose(b['alphas'], p['alphas'][:len(b['alphas'])], rtol=0, atol=0) and np.allclose(b['betas'], p['betas'][:len(b['betas'])], rtol=0, atol=0)
        assert b['total'] == p['total'] and b['inputs']['pattern'] == p['pattern']
        # the share comes from a tridiagonal eigenvector: its last bits depend on the LAPACK build (1e-15 failed on one machine, passed on another)
        assert abs(b['lowest']['share']-r['lowest']['share']) < 1e-12*max(1.0, abs(b['lowest']['share']))
        assert abs(sum(w for _, w in pp.poles(p['alphas'], p['betas'], E0, p['steps']))-1) < 1e-10
        assert abs(sum(x*x for x in p['pattern'])-1) < 1e-10 and abs(p['overlap_with_ground_state']) < 1e-8
assert seen == set(REF)
assert abs(REF[('M:B2', 'spin:B2')]['low'][0]-0.164189901) < 2e-9
# the two probes of kind M B2 see the same levels
a, b = bench[('M:B2', 'spin:B2')]['levels'], bench[('M:B2', 'chir:B2')]['levels']
assert all(abs(x[0]-y[0]) < 1e-6 for x, y in zip(a[:4], b[:4]))
print('test_probe_benchmarks: 8 probes, all checks passed')
