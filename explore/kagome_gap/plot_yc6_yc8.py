#!/usr/bin/env python3
"""YC6 / YC8 side by side.  (a) Energy per bond inside each ring of the lowest singlet (K = 0) against the position from
the middle of the cylinder (rings): the ring-to-ring alternation.  (b) <S_z> of every layer of the YC6 lowest triplet
(K = 0).  (c) YC8, triplet K = 1, (d) YC8, triplet K = 0, D = 2400: <S_z> of every layer (rings of 2c spins and layers of
c spins alternate; signed).

With MIRROR_DIR (the second-state results folder) the long cylinders in (b)-(d) show mirror-symmetric levels instead of
single DMRG states: YC6 96 spins = lowest level of the mirror subspace (state A), YC6 132 spins = lower level of the
2 x 2 {L, L'} pair, YC8 104 spins = lowest level of the 7-state mirror subspace in each momentum.  It also prints, for
each plotted triplet, the net S_z in the central three layers, in the central half and in the four layers next to each
end, with the uniform share (spin count / N) for comparison.

Usage: plot_yc6_yc8.py RESULTS_DIR out.png [MIRROR_DIR]"""
import sys, json, glob, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
mir = sys.argv[3] if len(sys.argv) > 3 else None
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})


def runs(pat):
    o = {}
    for f in sorted(glob.glob(os.path.join(res, pat))):
        for r in json.load(open(f))['runs']:
            o[(r['Sz'], r['K'])] = r
    return o


def pos(n):                                                            # layer index -> position from the middle, in rings
    return (np.arange(n) - (n-1)/2)/2


def ritz(f, keep=None, level=0):
    """Layer S_z of one Ritz level of a saved subspace (optionally of the states `keep` only)."""
    d = json.load(open(os.path.join(mir, f)))
    if keep is None:
        return np.array(d['ritz_layer_sz'][level]), d['ritz_levels'][level]
    S, H = (np.array(d[k])[np.ix_(keep, keep)] for k in ('S', 'H'))
    M = np.array(d['layer_sz_matrix'])[np.ix_(keep, keep)]
    w, U = np.linalg.eigh(S); X = U/np.sqrt(w)                       # S^{-1/2}
    e, V = np.linalg.eigh(X.T @ H @ X); v = X @ V[:, level]
    return np.einsum('i,ijl,j->l', v, M, v)/(v @ S @ v), e[level]


def shares(z, c):
    """Net S_z: central three layers, central half (centred window of whole layers, ring to ring, nearest N/2 spins),
    four layers next to each end; and the uniform shares of those windows."""
    n = len(z); size = np.array([2*c if l % 2 == 0 else c for l in range(n)]); N = size.sum(); m = (n-1)//2
    best = min((abs(size[m-h:m+h+1].sum() - N/2), h) for h in range(0, m+1, 2))[1]
    w3, wh = slice(m-1, m+2), slice(m-best, m+best+1)
    return dict(c3=z[w3].sum(), u3=size[w3].sum()/N, half=z[wh].sum(), uhalf=size[wh].sum()/N,
                ends=(z[:4].sum(), z[-4:].sum()), uend=size[:4].sum()/N, peak=sorted(np.argsort(z)[-2:].tolist()), zmax=z.max())


YC6 = [('yc6_60_D2400_rows_*.json', '60 spins', '#9ecae1'), ('yc6_96_D2400_rows_*.json', '96 spins', '#4292c6'), ('yc6_132_D1700_rows_*.json', '132 spins', '#08306b')]
YC8 = [('yc8_56_D2400_startA_s_*.json', '56 spins', '#fc9272'), ('yc8_104_D2400_startA_s_*.json', '104 spins', '#a50f15')]
if mir:                                                                # mirror-symmetric levels for the long cylinders
    YC6t = [('run', 'yc6_60_D2400_rows_*.json', '60 spins', '#9ecae1'),
            ('ritz', ('mirror96_4682041/ritz96_D2400_mirror.json', None), '96 spins', '#4292c6'),
            ('ritz', ('mirror132_4681982/ritz132_D2400_mirror.json', [0, 1]), '132 spins', '#08306b')]
    YC8t = {1: [('run', 'yc8_56_D2400_startB_t_*.json', '56 spins', '#fc9272'),
                ('ritz', ('mirror104_4681983/ritz104_K1_mirror.json', None), '104 spins', '#a50f15')],
            0: [('run', 'yc8_56_D2400_startB_t_*.json', '56 spins', '#fc9272'),
                ('ritz', ('mirror104k0_4682017/ritz104_K0_mirror.json', None), '104 spins', '#a50f15')]}
else:                                                                  # single DMRG states (first version of the figure)
    YC6t = [('run', p, l, c) for p, l, c in YC6]
    YC8t = {1: [('run', 'yc8_56_D2400_startB_t_*.json', '56 spins', '#fc9272'), ('run', 'yc8_104_D2400_startB_t_*.json', '104 spins, start B', '#a50f15'),
                ('run', 'yc8_104_D2400_startA_t_*.json', '104 spins, start A', '#ef3b2c'), ('run', 'yc8_104_D2400_t_*.json', '104 spins, random', '#67000d')],
            0: [('run', 'yc8_56_D2400_startB_t_*.json', '56 spins', '#fc9272'), ('run', 'yc8_104_D2400_t_*.json', '104 spins, random', '#67000d')]}


def triplet(kind, src, K):
    if kind == 'run':
        return np.array(runs(src)[(1, K)]['layer_sz']), None
    return ritz(*src)


fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
for (pat, lab, col), c in [(s, 3) for s in YC6] + [(s, 4) for s in YC8]:
    R = runs(pat)
    if (0, 0) not in R:
        continue
    ring = [q for q in R[(0, 0)]['rows'] if q['kind'] == 'ring']; n = len(R[(0, 0)]['layer_sz'])
    x = np.array([q['x'] for q in ring]); y = np.array([q['E'] for q in ring])/(2*c)
    ax[0].plot(x/2 - (n-1)/4, y, 'o-' if c == 3 else 's-', color=col, label=f'YC{2*c}, {lab}')
print(f'{"cylinder":22s} {"level":>13s}  central 3 (unif)   central half (unif)   4 end layers L / R (unif each)   peak layers')
for a, K, c, lst, mk in ((ax[1], 0, 3, YC6t, 'o-'), (ax[2], 1, 4, YC8t[1], 's-'), (ax[3], 0, 4, YC8t[0], 's-')):
    for kind, src, lab, col in lst:
        z, lev = triplet(kind, src, K); a.plot(pos(len(z)), z, mk, color=col, label=lab)
        s = shares(z, c)
        print(f'YC{2*c} K={K} {lab:12s} {"" if lev is None else f"{lev:13.8f}":>13s}  {s["c3"]:.3f} ({s["u3"]:.3f})      {s["half"]:.3f} ({s["uhalf"]:.3f})'
              f'          {s["ends"][0]:.3f} / {s["ends"][1]:.3f} ({s["uend"]:.3f})               {s["peak"]} max {s["zmax"]:.3f} of {len(z)}')
ax[0].set_ylim(-0.45, -0.14); ax[0].set_ylabel(r'energy per bond in a ring, singlet ($J$)'); ax[1].set_ylabel(r'$\langle S_z\rangle$ per layer, YC6 triplet $K=0$')
ax[2].set_ylabel(r'$\langle S_z\rangle$ per layer, YC8 triplet $K=1$'); ax[3].set_ylabel(r'$\langle S_z\rangle$ per layer, YC8 triplet $K=0$')
for a, l in zip(ax, 'abcd'):
    a.set_xlabel('position from the middle (rings)'); a.legend(fontsize=7, loc='upper right' if a is not ax[0] else 'lower center', ncol=1 if a is not ax[0] else 2); a.text(-0.2, 1.03, f'({l})', transform=a.transAxes, fontsize=10)
    if a is not ax[0]:
        a.axhline(0, color='0.75', lw=0.6, zorder=0)
fig.savefig(out, dpi=200); print('wrote', out)
