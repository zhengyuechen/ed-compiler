#!/usr/bin/env python3
"""Kagome Heisenberg reference levels from the su2ed scan logs (logs/su2ed-scan-*.out, one JSON line each).
Writes levels.json and prints the markdown tables of README.md.  Momentum: theta_i = k . a_i (a_1, a_2 at 60 degrees);
Gamma: theta = 0; M: 2 theta = 0 mod 2 pi; K: theta = (2/3, 4/3) pi or (4/3, 2/3) pi."""
import json, glob, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
KNOWN = {'24': (-10.589965547014, 0.207828742), '30': (-13.154318948470, 0.1528555364), '36a': (-15.787874847, 0.144945554),
         '36b': (-15.806927756, 0.170275671), '36c': (-15.814334002, 0.184874846), '36d': (-15.781555118990687, 0.164189902)}


def label(th):
    t = [round((x/math.pi) % 2, 6) % 2 for x in th]
    if all(abs(v) < 1e-6 for v in t):
        return 'Γ'
    if all(abs(v) < 1e-6 or abs(v-1) < 1e-6 for v in t):
        return 'M'
    if sorted(round(v*3) for v in t) == [2, 4] and all(abs(v*3-round(v*3)) < 1e-6 for v in t):
        return 'K'
    return ''


recs = {}
for f in sorted(glob.glob(os.path.join(HERE, 'logs', 'su2ed-scan-*.out'))):
    for line in open(f):
        if line.startswith('JSON '):
            d = json.loads(line[5:]); d['job'] = os.path.basename(f).split('-')[-1][:-4]; recs[d['name']] = d
out = []
for name in sorted(recs, key=lambda n: (recs[n]['N'], n)):
    d = recs[name]; E0 = min(L['E'] for L in d['levels'])
    lv = [dict(S=L['S'], theta_over_pi=[round((k/math.pi) % 2, 6) % 2 for k in L['K']], point=label(L['K']), dim=L['dim'],
               E=L['E'], E_minus_E0=L['E']-E0, lanczos_steps=L.get('steps')) for L in d['levels']]
    lv.sort(key=lambda L: (L['S'], L['E']))
    out.append(dict(name=name, N=d['N'], A1=d['A1'], A2=d['A2'], job=d['job'], E0=E0, E0_per_site=E0/d['N'],
                    triplet_gap=d['gap'], known=dict(E0=KNOWN[name][0], gap=KNOWN[name][1]), levels=lv))
json.dump(out, open(os.path.join(HERE, 'levels.json'), 'w'), indent=1)
print('| torus | N | A1, A2 | E0 | E0/N | triplet gap | known E0 / gap | job |\n|---|---|---|---|---|---|---|---|')
for t in out:
    print(f"| {t['name']} | {t['N']} | {t['A1']}, {t['A2']} | {t['E0']:.12f} | {t['E0_per_site']:.10f} | {t['triplet_gap']:.9f} | "
          f"{t['known']['E0']} / {t['known']['gap']} | {t['job']} |")
for t in out:
    print(f"\n**{t['name']}** (N = {t['N']}, A1 = {t['A1']}, A2 = {t['A2']})\n\n| S | θ/π | point | dim | E | E − E0 |\n|---|---|---|---|---|---|")
    for L in t['levels']:
        print(f"| {L['S']} | ({L['theta_over_pi'][0]:.4g}, {L['theta_over_pi'][1]:.4g}) | {L['point']} | {L['dim']:,} | {L['E']:.12f} | {L['E_minus_E0']:.9f} |")
