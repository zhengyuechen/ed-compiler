#!/usr/bin/env python3
"""Figure of the length comparison on YC6 (ring ends): (a) <S_z> per column (a three-spin layer and half of the ring on each side) in the lowest triplet, (b) energy of
the bonds touching each ring in the lowest singlet, (c) its change in the lowest triplet.  Position is counted from the
middle of the cylinder, in rings.  Usage: plot_length.py RESULTS_DIR out.png tag[,tag...]   tag e.g. 60_D2400"""
import sys, json, glob, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2, 'lines.markersize': 4, 'legend.frameon': False})


def rings(st):
    n = len(st); return np.array([st[2*j] + (st[2*j+1] if 2*j+1 < n else 0.0) for j in range((n+1)//2)])


fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True); col = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
for t, c in zip(tags, col):
    d = json.load(open(sorted(glob.glob(os.path.join(res, f'v3p_yc6_{t}_*.json')))[0])); R = {(r['Sz'], r['K']): r for r in d['runs'] if r['seed'] == 0}
    s = min((R[(0, K)] for K in (0, 1)), key=lambda r: r['E']); tr = min((R[(1, K)] for K in (0, 1)), key=lambda r: r['E'])
    s = R[(0, tr['K'])]                                                 # singlet of the same momentum as the triplet
    n = len(tr['layer_sz']); x = (np.arange(n) - (n-1)/2)/2; xr = x[::2]; lab = f"{d['N']} spins"
    z = np.array(tr['layer_sz']); col_sz = z[1::2] + 0.5*(z[0:-1:2] + z[2::2]); col_sz[0] += 0.5*z[0]; col_sz[-1] += 0.5*z[-1]
    ax[0].plot(x[1::2], col_sz, 'o-', color=c, label=lab)             # a three-spin layer and half of the ring on each side
    ax[1].plot(xr[1:-1], rings(s['energy_steps'])[1:-1], 'o-', color=c, label=lab)
    ax[2].plot(xr, rings(tr['energy_steps']) - rings(s['energy_steps']), 'o-', color=c, label=lab)
for a, yl in zip(ax, (r'$\langle S_z\rangle$ per column, lowest triplet', r'bond energy per ring, singlet ($J$)', r'change in the triplet ($J$)')):
    a.set_xlabel('position from the middle (rings)'); a.set_ylabel(yl); a.axhline(0, color='0.7', lw=0.6, zorder=0) if a is not ax[1] else None
ax[0].legend()
for a, l in zip(ax, 'abc'):
    a.text(-0.16, 1.02, f'({l})', transform=a.transAxes, fontsize=10)
fig.savefig(out, dpi=200); print('wrote', out)
