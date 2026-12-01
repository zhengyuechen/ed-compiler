#!/usr/bin/env python3
"""Table of the cut-variance diagnostic from the outputs of sz_cut.py and sz_cut_control.py.

    sz_cut_table.py DIR out.md        DIR holds szcut_*.json (sz_cut.py) and control_small_systems.json (sz_cut_control.py)

Per triplet: over the bonds whose mean S_z on the left, mu, lies in (0.35, 0.65): the excess of the variance of the left
S_z over the singlet at the same bond (smallest, largest, mean) and the mean excess divided by the mean of mu(1 - mu).
One S_z = 1 object on an independent background gives 1; the exact controls are listed with the same window."""
import sys, os, json, glob
import numpy as np
d, out = sys.argv[1], sys.argv[2]; lo, hi = 0.35, 0.65
L = ['| system | state | E | bonds with 0.35 < mu < 0.65 | mu there | excess variance: min / max / mean | mean excess / mean mu(1-mu) |', '|---|---|---|---|---|---|---|']
def row(name, state, E, bonds, mu, ex):
    sel = [i for i, m in enumerate(mu) if lo < m < hi]; m = np.array([mu[i] for i in sel]); e = np.array([ex[i] for i in sel])
    L.append(f'| {name} | {state} | {E} | {", ".join(str(bonds[i]) for i in sel)} | {m.min():.3f}-{m.max():.3f} | {e.min():+.3f} / {e.max():+.3f} / {e.mean():+.3f} | {e.mean()/(m*(1-m)).mean():+.2f} |')
for f in sorted(glob.glob(os.path.join(d, 'szcut_*.json')), key=lambda f: (('yc6' in f), int(''.join(c for c in os.path.basename(f).split('_')[-1] if c.isdigit())))):
    j = json.load(open(f)); S = j['states']; sing = [s for s in S if 2*s['nup'] == sum(s['layer_sizes'])]; V0 = np.array([c['var'] for c in sing[0]['cuts']])
    for s in S:
        if s in sing: continue
        mu = [c['mean'] for c in s['cuts']]; ex = np.array([c['var'] for c in s['cuts']]) - V0
        row(j['lattice'] + f", {sum(s['layer_sizes'])} spins", f"K={s['K']}, " + os.path.basename(s['file']).replace('.npz', ''), f"{s['energy']:.7f}", list(range(len(mu))), mu, ex)
for name, c in json.load(open(os.path.join(d, 'control_small_systems.json'))).items():
    r = c['rows']; row('exact control', name, f"gap {c['gap']:.4f}", [x[0] for x in r], [x[1] for x in r], [x[3] for x in r])
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
