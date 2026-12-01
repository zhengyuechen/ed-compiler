#!/usr/bin/env python3
"""YC6 figure from the row measurement.  Top: energy per bond of every row of bonds along the cylinder, lowest singlet
(line) and lowest triplet (points) of K = 0, for 60, 96, 132 spins; open grey = singlet, filled = triplet, circles = bonds inside a ring, triangles = bonds between a ring
and a three-spin layer; the bonds inside the two end rings lie far below (about -0.35 J) and are not drawn.
Bottom: <S_z> per column of the triplet against the distance from the left end (d) and against x/L (e); (f) the
132-spin triplet from three starts.  Usage: plot_yc6_rows.py RESULTS_DIR out.png"""
import sys, json, glob, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'legend.frameon': False})
L = lambda pat: {(r['Sz'], r['K'], r['seed']): r for r in json.load(open(sorted(glob.glob(os.path.join(res, pat)))[0]))['runs']}


def cols(z):
    z = np.array(z); c = z[1::2] + 0.5*(z[0:-1:2] + z[2::2]); c[0] += 0.5*z[0]; c[-1] += 0.5*z[-1]; return c


fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True); col = ['#1f77b4', '#d62728', '#2ca02c']
sets = [('yc6_60_D2400_rows_*.json', '60 spins'), ('yc6_96_D2400_rows_*.json', '96 spins'), ('yc6_132_D1700_rows_*.json', '132 spins')]
for a, (pat, lab), c in zip(ax[0], sets, col):
    z = L(pat); s, t = z[(0, 0, 0)], z[(1, 0, 0)]; x = np.array([q['x'] for q in s['rows']])/2; nb = 6.0; last = max(q['ring'] for q in s['rows'])
    es = np.array([q['E'] for q in s['rows']])/nb; et = np.array([q['E'] for q in t['rows']])/nb
    ring = np.array([q['kind'] == 'ring' for q in s['rows']]); end = np.array([q['kind'] == 'ring' and q['ring'] in (0, last) for q in s['rows']])
    for m, mk in ((ring & ~end, 'o'), (~ring, '^')):                  # singlet: open grey symbols joined by a line; triplet: filled
        a.plot(x[m], es[m], '-', color='0.75', lw=0.8, zorder=1); a.plot(x[m], es[m], mk, mfc='white', color='0.45', zorder=2)
        a.plot(x[m], et[m], mk, color=c, zorder=3)
    a.set_xlabel('position (rings from the left end)'); a.set_ylabel(r'energy per bond ($J$)'); a.text(0.5, 0.94, lab, transform=a.transAxes, ha='center', va='top')
for (pat, lab), c in zip(sets, col):
    cc = cols(L(pat)[(1, 0, 0)]['layer_sz']); n = len(cc)
    ax[1][0].plot(np.arange(n)+0.5, cc, 'o-', color=c, label=lab); ax[1][1].plot((np.arange(n)+0.5)/n, cc*n, 'o-', color=c, label=lab)
ax[1][0].set_xlabel('distance from the left end (columns)'); ax[1][0].set_ylabel(r'$\langle S_z\rangle$ per column'); ax[1][0].legend()
ax[1][1].set_xlabel(r'$x/L$'); ax[1][1].set_ylabel(r'$\langle S_z\rangle$ per column $\times$ columns')
st = [('v3p_yc6_132_D1200_*.json', (1, 0, 0), 'random start, seed 0'), ('yc6_132_D1200_startB_*.json', (1, 0, 0), 'patterned start B'), ('yc6_132_D1200_seeds_*.json', (1, 0, 2), 'random start, seed 2')]
for (pat, key, lab), c in zip(st, ['#2ca02c', '#ff7f0e', '#7f7f7f']):
    cc = cols(L(pat)[key]['layer_sz']); ax[1][2].plot(np.arange(len(cc))+0.5, cc, 'o-', color=c, label=lab)
ax[1][2].set_xlabel('distance from the left end (columns)'); ax[1][2].set_ylabel(r'$\langle S_z\rangle$ per column, 132 spins'); ax[1][2].legend()
for a, l in zip(ax.ravel(), 'abcdef'):
    a.text(-0.2, 1.03, f'({l})', transform=a.transAxes, fontsize=10)
fig.savefig(out, dpi=200); print('wrote', out)
