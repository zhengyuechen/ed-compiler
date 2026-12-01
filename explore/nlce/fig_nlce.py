#!/usr/bin/env python3
"""Figure for the NLCE look: specific heat per site of the kagome Heisenberg antiferromagnet, NLCE (triangle expansion,
orders 5-8, bare and resummed) against our finite-temperature Lanczos result on the 36-site torus.
Usage: fig_nlce.py nlce_order8.npz k36_thermo.json out.png"""
import sys, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nlce_kagome import wynn, euler

z = np.load(sys.argv[1]); d = json.load(open(sys.argv[2])); T = z['T']; C = z['C']; nmax = C.shape[0]-1
Tf = np.array(d['T']); f = d['fields']['0.0']; Cf = np.array(f['C']); ef = np.array(f['C_half_diff'])
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2, 'legend.frameon': False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
cols = {5: '#B4B2A9', 6: '#85B7EB', 7: '#378ADD', 8: '#0C447C'}
a = ax[0]
for n in (5, 6, 7, 8):
    a.plot(T, C[n], color=cols[n], label=f'NLCE order {n}')
Ce = euler(C, 4)[-1]; Cw = wynn(C[3:])
a.plot(T, Cw, color='#D85A30', ls='--', label='NLCE, Wynn')
a.plot(T, Ce, color='#1D9E75', ls=':', label='NLCE, Euler')
a.plot(Tf, Cf, color='k', lw=1.6, label='36 sites, FTLM')
a.set_xscale('log'); a.set_xlim(0.08, 4); a.set_ylim(0, 0.26); a.set_xlabel('$T/J$'); a.set_ylabel('$C/N$'); a.legend(fontsize=7, loc='upper right')
from scipy.interpolate import CubicSpline
b = ax[1]; Ci = CubicSpline(np.log(Tf), Cf)(np.log(T))
for n in (6, 7, 8):
    b.plot(T, np.abs(C[n]-Ci), color=cols[n], label=f'order {n}')
b.plot(T, np.abs(Cw-Ci), color='#D85A30', ls='--', label='Wynn')
b.plot(Tf, np.maximum(ef, 1e-7), color='k', lw=0.8, ls='-.', label='FTLM half-split')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(0.08, 4); b.set_ylim(1e-6, 1); b.set_xlabel('$T/J$'); b.set_ylabel('|NLCE $-$ 36 sites|, $C/N$'); b.legend(fontsize=7)
fig.savefig(sys.argv[3], dpi=220)
for t in (2.0, 1.0, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15):
    i = int(np.argmin(abs(T-t))); print(f'T = {T[i]:.3f}: 36 sites {Ci[i]:.5f}; NLCE orders 6, 7, 8: {C[6, i]:.5f} {C[7, i]:.5f} {C[8, i]:.5f}; Wynn {Cw[i]:.5f}; Euler {Ce[i]:.5f}')
