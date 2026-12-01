#!/usr/bin/env python3
"""Table of the H100 adaptive runs (adaptive_h100.py JSON files): per sector, start and ladder the time to the stop of the
closing rule, the energy there, its distance to the lowest energy of that sector in any run given (also the production
files of kg_run2.py), and the re-expansion check and the continuation with the full standard ladder.

    compare_adaptive.py RUN.json ... [--prod PROD.json ...]"""
import sys, json, collections
args = sys.argv[1:]; prod = args[args.index('--prod')+1:] if '--prod' in args else []; runs = args[:args.index('--prod')] if '--prod' in args else args
R = [json.load(open(f)) for f in runs]
best = collections.defaultdict(lambda: float('inf'))
for d in R:
    for key in ('main', 'challenge', 'continue'):
        if key in d:
            best[(d['Sz'], d['K'])] = min(best[(d['Sz'], d['K'])], d[key]['E'])
for f in prod:
    for r in json.load(open(f))['runs']:
        best[(r['Sz'], r['K'])] = min(best[(r['Sz'], r['K'])], r['E'])
STD = [1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 1e-5, 1e-6]
lad = lambda d: 'standard' if d['ladder'] == STD else 'standard twice' if d['ladder'] == STD*2 else ', '.join(f'{a:.0e}' for a in d['ladder'])
print('| sector | start | ladder | sweeps at D (rule) | time to stop | energy at stop | above lowest known | re-expansion check: dE, time | continuation: dE, layer S_z, rows, time |')
print('|---|---|---|---|---|---|---|---|---|')
for d in sorted(R, key=lambda d: (d['Sz'], d['K'], d['start'], d['ladder'] != STD, lad(d))):
    m = d['main']; nD = sum(1 for s in m['sweeps'] if s['phase'] not in ('warm-up', 'pattern'))
    ch = d.get('challenge'); co = d.get('continue'); b = best[(d['Sz'], d['K'])]
    chs = f"{ch['change']['energy']:+.1e}, {ch['seconds']:.0f} s" if ch else '–'
    cos = f"{co['change']['energy']:+.1e}, {co['change']['layer_sz']:.1e}, {co['change']['rows']:.1e}, {co['seconds']:.0f} s" if co else '–'
    print(f"| S_z={d['Sz']} K={d['K']} | {d['start']} | {lad(d)} | {nD} ({m['rule_sweeps']}) | {m['seconds']:.0f} s | {m['E']:.9f} | {m['E']-b:.1e} | {chs} | {cos} |")
print('\nlowest known: ' + ', '.join(f'S_z={k[0]} K={k[1]}: {v:.9f}' for k, v in sorted(best.items())))
