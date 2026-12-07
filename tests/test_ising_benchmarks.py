#!/usr/bin/env python3
"""Benchmark numbers of the first-order calculation (tests/data/kagome-ising-first-order/benchmarks.json).

Recomputed here with bench/spectra/ising_eff.py, S_z = 0 only (about a minute on a laptop, no GPU): the number of Ising ground
states, the lowest first-order level and the lowest level of every momentum sector on the 12-, 18- and both 24-site
tori.  Read from the stored outputs and compared with the file: the 30-site tori.  Then the statements of the note:
on a torus with a two-cell period the sectors of the half without the ground state have their lowest energy raised
(all four on 24 sites; on 18 and 30 sites all but k = 0, which keeps one level low); without such a period no sector
is raised."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench', 'spectra'))
import numpy as np
import ising_eff as ie

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests', 'data', 'kagome-ising-first-order')
bench = {t['label']: t for t in json.load(open(os.path.join(R, 'benchmarks.json')))['tori']}
REF = {   # configurations, eps0, sorted lowest S_z = 0 level of every momentum sector above eps0
    '12': (450, -2.886001, [0.000000, 0.383610, 0.383610, 0.383610]),
    '18': (8882, -4.093211, [0.000000, 0.064564, 0.098585, 0.098585, 0.351479, 0.351479]),
    '24n': (181122, -5.467482, [0.000000, 0.059810, 0.160034, 0.160034, 0.363763, 0.363763, 0.363763, 0.363763]),
    '24w': (174786, -5.178862, [0.000000, 0.113610, 0.113610, 0.117741, 0.118380, 0.118380, 0.118380, 0.118380]),
    '30n': (3723506, -6.770402, [0.000000, 0.000000, 0.009695, 0.072410, 0.072410, 0.073486, 0.303706, 0.303706, 0.303706, 0.303706]),
    '30w': (3524786, -6.336476, [0.000000, 0.000000, 0.002809, 0.007567, 0.007567, 0.013400, 0.013400, 0.016169, 0.018238, 0.018238]),
}
for lab, (nconf, e0, gaps) in REF.items():
    t = bench[lab]
    got = sorted(s['levels'][0] for s in t['sectors'])
    assert t['configurations'] == nconf and abs(t['eps0']-e0) < 1e-6 and np.abs(np.array(got)-np.array(gaps)).max() < 1e-6, (lab, t['eps0'], got)
for lab in ('12', '18', '24n', '24w'):
    t = bench[lab]
    r = ie.run(lab, t['cluster'], full=3000, T=None, log=lambda s: None, szmax=0)
    assert r['configurations'] == t['configurations'] and abs(r['eps0']-t['eps0']) < 1e-8, (lab, r['eps0'], t['eps0'])
    new = {tuple(round(x, 4) for x in k): g for g, k, _ in r['Sz0_gaps']}
    for s in t['sectors']:
        assert abs(new[tuple(round(x, 4) for x in s['k_over_pi'])]-s['levels'][0]) < 1e-8, (lab, s)
    print(f"{lab:>4}: {r['configurations']} configurations, eps0 = {r['eps0']:.6f}, {len(t['sectors'])} momentum sectors recomputed")
# the statements
t = bench['24n']; assert t['other_half']['sectors'] == 4 and t['other_half']['sectors_raised'] == 4 and abs(t['other_half']['raised']-0.363763) < 1e-6
assert max(t['half_with_ground_state']['lowest_energies']) < 0.17
for lab, raised, k0, nxt in (('18', 0.351479, 0.064564, 0.333280), ('30n', 0.303706, 0.073486, 0.303706)):
    o = bench[lab]['other_half']
    assert o['sectors_raised'] == o['sectors']-1 and abs(o['raised']-raised) < 1e-6 and len(o['exceptions']) == 1
    ex = o['exceptions'][0]
    assert max(abs(x % 2) for x in ex['k_over_pi']) < 1e-9 and abs(ex['levels'][0]-k0) < 1e-6 and abs(ex['levels'][1]-nxt) < 1e-5
    assert max(bench[lab]['half_with_ground_state']['lowest_energies']) < 0.1
assert bench['12']['all_sectors_raised'] == 3 and bench['24w']['largest_lowest_energy'] < 0.12 and bench['30w']['largest_lowest_energy'] < 0.02
# exact levels at alpha = 0.02 on the narrow 24-site torus approach the first-order ones
ex = next(e for e in json.load(open(os.path.join(R, 'benchmarks.json')))['exact_small_alpha'] if e['cluster'] == [2, 2, -2, 2] and abs(e['alpha']-0.02) < 1e-12)
g = sorted(x for _, x in ex['sectors'])
assert abs(g[-1]-0.373605) < 1e-5 and abs(g[1]-0.063939) < 1e-5 and abs(ex['eps0']+5.541516) < 1e-5
print('test_ising_benchmarks: all checks passed')
