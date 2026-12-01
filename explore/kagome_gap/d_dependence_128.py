#!/usr/bin/env python3
"""Kagome gap stage 4.4: energies of the 128-spin K = 1 states A, N (one-sided), C, F (two-sided) and of the
singlet S against the bond dimension D.

    d_dependence_128.py DIR [out.md]        DIR holds p128_D<D>_<tag>_<job>.json (stage4.py cont: one ladder + up to 12 closings)

Two kinds of rows, kept apart: "source" = the stored D = 2400 state each continuation started from (its
energy is the E_source of the files; different schedules), and "continued" = the result of the same schedule at every D,
D = 2400 included.  Differences are formed from total energies, so the singlet reference drops out.  Fits a + b/D and
a + b/D^2: once through D = 1600, 2000 and the source at 2400 (the three points available first), once through all
continued points.  The existing D = 3200 single states of A and S (128_D3200/) test the 1/D line for E_A - E_S."""
import sys, os, json, glob
import numpy as np
d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None; E = {}; src = {}; info = {}; L = []
for f in sorted(glob.glob(os.path.join(d, 'p128_D*_*.json'))):
    b = os.path.basename(f).split('_'); D = int(b[1][1:]); tag = b[2]; r = json.load(open(f))['runs'][0]; e = [x['E'] for x in r['sweeps']]
    E[(tag, D)] = r['E']; src[tag] = r['E_source']; info[(tag, D)] = (abs(r['overlap_with_source']), len(e), e[-1] - e[-2])
tags = ['S', 'A', 'N', 'C', 'F']; Ds = sorted({D for _, D in E}); pairs = [('C', 'A'), ('F', 'A'), ('N', 'A'), ('C', 'N'), ('F', 'N'), ('F', 'C')]


def say(x=''):
    print(x); L.append(x)


def row(name, e):
    return f'| {name} | ' + ' | '.join(f'{e[t]:.7f}' for t in tags) + ' | ' + ' | '.join(f'{e[a]-e[b]:+.9f}' for a, b in pairs) + ' |'


say('| D | ' + ' | '.join(f'E_{t}' for t in tags) + ' | ' + ' | '.join(f'{a}-{b}' for a, b in pairs) + ' |'); say('|---' * (1 + len(tags) + len(pairs)) + '|')
for D in Ds:
    if all((t, D) in E for t in tags):
        say(row(f'{D}, continued', {t: E[(t, D)] for t in tags}))
say(row('2400, source states', src)); say()
say('| D, state | overlap with its source | sweeps | last change of E |'); say('|---|---|---|---|')
for (t, D), (ov, n, de) in sorted(info.items(), key=lambda x: (x[0][1], tags.index(x[0][0]))):
    say(f'| {D}, {t} | {ov:.5f} | {n} | {de:+.1e} |')
if all((t, 2400) in E for t in tags):
    say(); say('Same D = 2400, one more pass of the schedule (continued minus source): ' + ', '.join(f'{t} {E[(t, 2400)]-src[t]:+.2e}' for t in tags) + '; differences ' + ', '.join(f'{a}-{b} {(E[(a, 2400)]-E[(b, 2400)])-(src[a]-src[b]):+.2e}' for a, b in pairs))


def fits(points, label):
    """points: {D: {tag: E}}"""
    x = np.array(sorted(points)); say(); say(f'Fits through {label} (D = {", ".join(str(v) for v in x)}): intercepts'); say('| difference | a + b/D | a + b/D^2 |'); say('|---|---|---|')
    for a, b in pairs:
        y = np.array([points[D][a] - points[D][b] for D in x]); c1 = np.polyfit(1.0/x, y, 1); c2 = np.polyfit(1.0/x**2, y, 1); say(f'| {a}-{b} | {c1[1]:+.9f} | {c2[1]:+.9f} |')
    y = np.array([points[D]['A'] - points[D]['S'] for D in x]); c1 = np.polyfit(1.0/x, y, 1); return c1


three = {D: {t: E[(t, D)] for t in tags} for D in (1600, 2000) if all((t, D) in E for t in tags)}; three[2400] = dict(src)
c = fits(three, 'the first three points, source states at 2400')
f32 = sorted(glob.glob(os.path.join(d, '..', '..', '128_D3200', 'd128_K1A_*.json'))) + sorted(glob.glob(os.path.join(d, '..', '..', '128_D3200', 'd128_S_*.json')))
if len(f32) == 2:
    ea, es = (json.load(open(f))['runs'][0]['E'] for f in f32); say(); say(f'D = 3200 check of the 1/D line for E_A - E_S: predicted {c[1] + c[0]/3200:.9f}, measured {ea - es:.9f} (single stored states), predicted minus measured {c[1] + c[0]/3200 - (ea - es):+.9f}')
cont = {D: {t: E[(t, D)] for t in tags} for D in Ds if all((t, D) in E for t in tags)}
if len(cont) > 3:
    fits(cont, 'all continued points'); hi = {D: v for D, v in cont.items() if D >= 1600}
    if len(hi) >= 3 and len(hi) < len(cont):
        fits(hi, 'the continued points with D >= 1600')
if out:
    open(out, 'w').write('\n'.join(L) + '\n')
