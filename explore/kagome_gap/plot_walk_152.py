#!/usr/bin/env python3
"""Kagome gap stage 4.4: sweep-by-sweep path of one free continuation given as consecutive stretches (s4_orth.py outputs).

    plot_walk_152.py E_singlet out.png out.md stretch1.json stretch2.json ... [show=30,46,50,54,62,69]

Sweeps are numbered through all stretches.  (a) signed <S_z> per site against the layer at the sweeps of show= (light to
dark; the last one = the final state, drawn with squares); (b) E - E_singlet against the sweep (axis limited to the range of the sweeps without expansion); (c) net S_z of the left
half and of the right half of the layers (the middle layer left out) and, dashed, of the nine layers around the middle.
Grey bands in (b), (c): sweeps with a nonzero expansion weight (the ladder at the start of every stretch).
out.md: per shown sweep the same numbers, the three largest layers, the change of E in that sweep, and the overlaps with
the watched states recorded by the run."""
import sys, json
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})
ES, out, md = float(sys.argv[1]), sys.argv[2], sys.argv[3]; files = [x for x in sys.argv[4:] if not x.startswith('show=')]
runs = [json.load(open(f))['runs'][0] for f in files]; sw = [s for r in runs for s in r['sweeps']]; base = list(runs[-1]['overlaps_with_base'])
show = next(([int(y) for y in x[5:].split(',')] for x in sys.argv[4:] if x.startswith('show=')), [len(sw)])
Z = np.array([s['layer_sz'] for s in sw]); E = np.array([s['E'] for s in sw]); al = np.array([s['alpha'] for s in sw]); n = Z.shape[1]; m = (n - 1)//2
size = np.array([8 if l % 2 == 0 else 4 for l in range(n)]); x = np.arange(n); t = np.arange(1, len(sw) + 1)
fig, ax = plt.subplots(3, 1, figsize=(7.0, 6.4), constrained_layout=True, height_ratios=[1.5, 1, 1]); cm = plt.cm.viridis_r; H = []
for j, k in enumerate(show):
    c = cm(0.15 + 0.8*j/max(1, len(show) - 1)); last = j == len(show) - 1
    h, = ax[0].plot(x, Z[k-1]/size, '-s' if last else '-o', color=c, lw=1.3 if last else 0.9, ms=3.5 if last else 2.5, zorder=2 + j); H.append(h)
ax[0].axhline(0, color='0.6', lw=0.5, zorder=1); ax[0].set_xlabel('layer (0 = left end ring)'); ax[0].set_ylabel(r'$\langle S_z\rangle$ per site', fontsize=8)
fig.legend(H, [f'sweep {k}' for k in show], loc='outside upper center', ncol=len(show), fontsize=7.5)
for a in ax[1:]:
    for k in np.nonzero(al > 0)[0]:
        a.axvspan(k + 0.5, k + 1.5, color='0.9', lw=0, zorder=0)
    for k in show:
        a.axvline(k, color='0.5', lw=0.5, ls=':', zorder=1)
ax[1].plot(t, E - ES, '-', color='k'); g = (E - ES)[np.nonzero(al == 0)[0]]; ax[1].set_ylim(g.min() - 0.08*(g.max() - g.min()), g.max() + 0.25*(g.max() - g.min())); ax[1].set_ylabel(r'$E - E_{\rm singlet}$', fontsize=8); ax[1].set_xticklabels([])
h1, = ax[2].plot(t, Z[:, :m].sum(1), '-', color='#a50f15'); h2, = ax[2].plot(t, Z[:, m+1:].sum(1), '-', color='#08519c'); h3, = ax[2].plot(t, Z[:, m-4:m+5].sum(1), '--', color='0.3', lw=0.9)
ax[2].set_ylabel(r'net $S_z$', fontsize=8); ax[2].set_xlabel('sweep'); ax[2].legend([h1, h2, h3], ['left half', 'right half', 'nine middle layers'], loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7.5)
for a, s in zip(ax, 'abc'):
    a.text(-0.115, 1.0, f'({s})', transform=a.transAxes, fontsize=10)
fig.savefig(out, dpi=200)
L = ['| sweep | expansion weight | E | E − E_singlet | change of E in this sweep | left half S_z | nine middle layers S_z | right half S_z | three largest layers: layer S_z | overlaps with ' + ', '.join(base) + ' |', '|---|---|---|---|---|---|---|---|---|---|']
for k in sorted(set(show) | {1, len(sw)}):
    z = Z[k-1]; pk = np.argsort(z)[-3:][::-1]; d = '' if k == 1 else f'{E[k-1] - E[k-2]:+.1e}'
    L.append(f'| {k} | {al[k-1]:g} | {E[k-1]:.7f} | {E[k-1] - ES:.6f} | {d} | {z[:m].sum():.3f} | {z[m-4:m+5].sum():.3f} | {z[m+1:].sum():.3f} | ' + ', '.join(f'{p} {z[p]:.3f}' for p in pk) + ' | ' + ', '.join(f'{abs(o):.4f}' for o in sw[k-1]['overlaps']) + ' |')
quiet = [k for k in range(2, len(sw) + 1) if al[k-1] == 0 and al[k-2] == 0]; kq = min(quiet, key=lambda k: abs(E[k-1] - E[k-2]))
L += ['', f'Smallest |change of E| between two sweeps without expansion: {E[kq-1] - E[kq-2]:+.1e} at sweep {kq}; stopping rule of the run: 1e-7.',
      f'Layers of the middle block: {m-4}-{m+4} ({int(size[m-4:m+5].sum())} spins); left half = layers 0-{m-1}, right half = layers {m+1}-{n-1}.']
open(md, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('wrote', out, md)
