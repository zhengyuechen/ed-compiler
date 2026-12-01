#!/usr/bin/env python3
"""Figures from thermo_xxz_report.py JSON (no titles; captions go in the report).  Usage: plot_xxz.py file.json OUTSTEM"""
import sys, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); stem = sys.argv[2]
T = np.array(d['T']); H = np.array(d['h']); C = np.array(d['C']); Ch = np.array(d['C_half_diff']); S = np.array(d['S']); m = np.array(d['m'])
N = d['N']; hsat = d['h_sat']; hmax = H[-1]
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0})
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for frac, c in zip((0, 0.2, 0.4, 0.6, 0.8, 1.0), plt.cm.viridis(np.linspace(0, 0.9, 6))):
    i = int(round(frac*hsat/hmax*(len(H)-1)))
    ax.plot(T, C[i], color=c, label=f'{H[i]:.2f}'); ax.fill_between(T, C[i]-Ch[i], C[i]+Ch[i], color=c, alpha=0.25, lw=0)
ax.set_xscale('log'); ax.set_xlim(0.02, 10); ax.set_xlabel('$T/J_z$'); ax.set_ylabel('$C/N$'); ax.legend(title='$h/J_z$', fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(stem+'_C.png', dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
hs_, ms_ = [0.0], [d['magnetisation_steps'][0]['M_from']/(N/2)]
for s in d['magnetisation_steps']:
    hs_ += [s['h'], s['h']]; ms_ += [s['M_from']/(N/2), s['M_to']/(N/2)]
hs_.append(hmax); ms_.append(1.0)
ax.plot(hs_, ms_, color='k', label='0')
for t, c in zip((0.05, 0.1, 0.2), plt.cm.plasma(np.linspace(0.1, 0.7, 3))):
    j = int(np.argmin(np.abs(T-t))); ax.plot(H, m[:, j], color=c, label=f'{T[j]:.2f}')
ax.axhline(1/3, color='0.7', lw=0.5, ls=':'); ax.set_xlim(0, hmax); ax.set_ylim(0, 1.02)
ax.set_xlabel('$h/J_z$'); ax.set_ylabel('$M/M_{sat}$'); ax.legend(title='$T/J_z$', fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(stem+'_M.png', dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
pc = ax.pcolormesh(H, T, S.T, shading='auto', cmap='magma', vmin=0, vmax=math.log(2))
for s0, row in d['isentropes'].items():
    y = np.array([v if v is not None else np.nan for v in row]); ax.plot(H, y, color='w', lw=0.6)
ax.set_yscale('log'); ax.set_ylim(0.02, 3); ax.set_xlabel('$h/J_z$'); ax.set_ylabel('$T/J_z$')
fig.colorbar(pc, ax=ax, label='$S/N$'); fig.tight_layout(); fig.savefig(stem+'_S.png', dpi=200); plt.close(fig)
print('ok', stem)
