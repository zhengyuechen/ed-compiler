#!/usr/bin/env python3
"""Lowest first-order level of S_z = 0 at every momentum, one column per torus (data: ising_eff.py).

    fig_ising_levels.py <out.png> <eff.json>[,<eff.json>...] <label>[@<x,y>] ...

@x,y: the translation by one lattice constant along a period two lattice constants long; momenta with phase -1 under it
are drawn as open circles, those with phase +1 as filled ones.  Without it all are filled."""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
                     'legend.fontsize': 7, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
eff = {}
for f in sys.argv[2].split(','):
    for r in json.load(open(f)):
        eff[r['label']] = r
items = sys.argv[3:]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ticks = []
for x, it in enumerate(items):
    lab, _, tr = it.partition('@')
    r = eff[lab]
    a = r['order2'].index([int(v) for v in tr.split(',')]) if tr else None
    gaps = sorted((g, (s[a] if a is not None else 1)) for g, k, s in r['Sz0_gaps'])
    seen = {}
    for g, s in gaps:
        key = (round(g, 3), s); n = seen.get(key, 0); seen[key] = n+1
        ax.plot(x+0.11*n-0.11*(sum(1 for g2, s2 in gaps if (round(g2, 3), s2) == key)-1)/2, g, 'o', ms=4.2, mew=0.9, color='#111111',
                mfc='#111111' if s == 1 else 'white')
    ticks.append(f"{r['N']}\n({','.join(str(v) for v in r['cluster'][:2])}),({','.join(str(v) for v in r['cluster'][2:])})")
ax.set_xticks(range(len(items))); ax.set_xticklabels(ticks, fontsize=6)
ax.set_xlim(-0.6, len(items)-0.4); ax.set_ylim(-0.02, 0.42)
ax.set_ylabel(r'$(\epsilon_k - \epsilon_0)$, units of $\alpha$')
ax.tick_params(length=2.5, width=0.6)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.savefig(sys.argv[1], bbox_inches='tight')
print('wrote', sys.argv[1])
