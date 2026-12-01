#!/usr/bin/env python3
"""Spectral functions of the probes of probe_run.py, normalised to unit total weight and broadened.

    fig_probe.py <out.png> [--sigma 0.02] [--xmax 1.0] <probes_*.json> ...

One panel per probe type (site spin, triangle vector chirality), one curve per kind (momentum and irrep).  Each pole
of the Lanczos run becomes a Gaussian of width sigma."""
import sys, json, argparse
import numpy as np
from scipy.linalg import eigh_tridiagonal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
                     'legend.fontsize': 7, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('files', nargs='+'); ap.add_argument('--sigma', type=float, default=0.02); ap.add_argument('--xmax', type=float, default=1.0)
a = ap.parse_args()
TEX = {'G': r'$\Gamma$', 'M': 'M'}
COL = {'G:E2': '#2471a3', 'M:A1': '#1e8449', 'M:B1': '#b9770e', 'M:B2': '#c0392b', 'G:A2': '#2471a3', 'G:B1': '#7d3c98', 'M:A2': '#1e8449'}
w = np.linspace(0, a.xmax, 1600)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.22))
for f in a.files:
    d = json.load(open(f))
    for p in d['probes']:
        typ = p['probe'].split(':')[0]
        ax = axs[0 if typ == 'spin' else 1]
        m = p['steps']
        th, U = eigh_tridiagonal(np.array(p['alphas'][:m]), np.array(p['betas'][:m-1]))
        x = th-d['E0']; wt = U[0]**2
        A = (wt[None, :]*np.exp(-0.5*((w[:, None]-x[None, :])/a.sigma)**2)).sum(axis=1)/(a.sigma*np.sqrt(2*np.pi))
        s, ir = p['kind'].split(':')
        ax.plot(w, A, '-', lw=0.9, color=COL.get(p['kind'], '#111111'), label=f'{TEX[s]} {ir[0]}$_{ir[1]}$')
for ax, letter in zip(axs, 'ab'):
    ax.set_xlim(0, a.xmax); ax.set_ylim(0, None); ax.set_xlabel(r'$\omega$')
    ax.tick_params(length=2.5, width=0.6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(loc='upper right', handlelength=1.4)
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontweight='bold', fontsize=9, ha='right', va='bottom')
axs[0].set_ylabel('spectral function / total weight')
fig.savefig(a.out, bbox_inches='tight')
print('wrote', a.out)
