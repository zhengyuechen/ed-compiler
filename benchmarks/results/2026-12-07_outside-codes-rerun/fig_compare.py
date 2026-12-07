#!/usr/bin/env python3
"""Two panels: (a) time of the other package / time of ed-compiler, (b) peak memory of the other package / that of
ed-compiler, same problem and same machine (rows.json, 2026-12-07, main 3ca6403).  memory null = not measured
like-for-like.  Grey bars: the other package needs less.

    python fig_compare.py rows.json out_prefix"""
import sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = json.load(open(sys.argv[1]))['rows']
out = sys.argv[2]
BLUE, GREY, INK, MUTED, GRID = '#2a78d6', '#a9a8a1', '#0b0b0b', '#52514e', '#e1e0d9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': 0.6, 'xtick.direction': 'in',
                     'xtick.major.width': 0.6, 'ytick.major.size': 0, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': INK, 'axes.labelcolor': INK})
ys, y, prev = [], 0.0, None                       # top to bottom, a half-row gap between groups
for r in rows:
    if prev is not None and r['group'] != prev:
        y += 0.55
    ys.append(-y); y += 1.0; prev = r['group']
fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.27 * y + 0.7), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, key, xlabel, letter in ((axes[0], 'time', 'time, other / ed-compiler', 'a'),
                                (axes[1], 'memory', 'peak memory, other / ed-compiler', 'b')):
    for yy, r in zip(ys, rows):
        v = r[key]
        if v is None:
            continue
        up = v >= 1
        ax.barh(yy, (v - 1) if up else (1 - v), left=1.0 if up else v, height=0.64, color=BLUE if up else GREY, lw=0)
        ax.text(v * 1.07 if up else v / 1.07, yy, (f'{v:.2f}×' if v < 1 else f'{v:.1f}×' if v < 10 else f'{v:.0f}×'), va='center',
                ha='left' if up else 'right', fontsize=7, color=INK)
    ax.set_xscale('log')
    ax.set_xlim(0.25, 60)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax.minorticks_off()
    ax.axvline(1.0, color=MUTED, lw=0.6)
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_title(f'({letter})', loc='left', fontsize=8.5, fontweight='bold', pad=3)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([r['label'] for r in rows])
axes[0].set_ylim(min(ys) - 0.6, 0.6)
fig.savefig(out + '.pdf', bbox_inches='tight')
fig.savefig(out + '.png', dpi=300, bbox_inches='tight')
print('written', out)
