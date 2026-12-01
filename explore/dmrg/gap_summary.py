#!/usr/bin/env python3
"""Gap and position of the extra spin from the states written by state_profile.py.

    gap_summary.py <results dir> [figure.png]

For every cylinder length and bond dimension found: E(S_z = 0), E(S_z = 1) in the momenta that were run, the gap
between the lowest of each, and the share of the extra unit of S_z in the left, middle and right third of the layers."""
import sys, os, glob, re
import numpy as np

d = sys.argv[1]; rows = {}
for f in sorted(glob.glob(os.path.join(d, 'yc6_*_nup*_K*_D*.npz'))):
    N, nup, K, D = (int(x) for x in re.search(r'yc6_(\d+)_nup(\d+)_K(\d+)_D(\d+)', f).groups()); z = np.load(f)
    rows[(N, D, nup-N//2, K)] = (float(z['E']), z['sz_layer'])
out = []
for N, D in sorted({(k[0], k[1]) for k in rows}):
    e0 = {K: rows[(N, D, 0, K)][0] for K in (0, 1) if (N, D, 0, K) in rows}; e1 = {K: rows[(N, D, 1, K)][0] for K in (0, 1) if (N, D, 1, K) in rows}
    if not e0 or not e1:
        continue
    K1 = min(e1, key=e1.get); gap = e1[K1] - min(e0.values()); sz = rows[(N, D, 1, K1)][1]; n = len(sz); t = n//3
    thirds = (sz[:t].sum(), sz[t:n-t].sum(), sz[n-t:].sum()); out.append((N, D, gap, sz))
    print(f'N = {N:3d}, D = {D:4d}: E0 = ' + ', '.join(f'K={K}: {e:.6f}' for K, e in e0.items()) + ' | E1 = ' + ', '.join(f'K={K}: {e:.6f}' for K, e in e1.items())
          + f' | gap = {gap:.6f} (triplet K = {K1}' + (f', other K higher by {max(e1.values())-min(e1.values()):.6f}' if len(e1) > 1 else '') + ')'
          + f' | extra spin in thirds of the length: {thirds[0]:.3f} / {thirds[1]:.3f} / {thirds[2]:.3f}')
if len(sys.argv) > 2:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8, 'legend.fontsize': 7,
                         'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.32))
    best = {}
    for N, D, gap, sz in out:
        if N not in best or D > best[N][0]:
            best[N] = (D, sz)
    for (N, (D, sz)), col in zip(sorted(best.items()), ('#111111', '#c0392b', '#2471a3', '#1e8449')):
        cols = sz.reshape(-1, 2).sum(1)                               # one ring and its layer of single spins = one column of unit cells
        a.plot(np.arange(1, len(cols)+1), cols, 'o-', ms=3, lw=0.9, color=col, label=f'{N} spins, $D$ = {D}')
    a.axhline(0, color='0.6', lw=0.5); a.set_xlabel('column of unit cells along the cylinder'); a.set_ylabel(r'$\langle S^z \rangle$ of the column, state $S_z = 1$'); a.legend()
    for N, col in zip(sorted({o[0] for o in out}), ('#111111', '#c0392b', '#2471a3', '#1e8449')):
        pts = sorted((D, g) for n, D, g, _ in out if n == N); b.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', ms=3, lw=0.9, color=col)
    b.set_xscale('log'); b.set_xlabel('$D$'); b.set_ylabel(r'$E(S_z = 1) - E(S_z = 0)$'); b.set_xticks([400, 800, 1600, 3200]); b.set_xticklabels(['400', '800', '1600', '3200']); b.minorticks_off()
    for ax in (a, b):
        ax.tick_params(length=2.5, width=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.savefig(sys.argv[2], bbox_inches='tight')
