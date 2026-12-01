#!/usr/bin/env python3
"""Kagome gap stage 4, end-bond test on YC8 56 spins (5 rings): how the lowest singlet and the triplets K = 1, K = 0
change when the bonds inside both end rings and between each end ring and its neighbouring layer are scaled by 1 + x.

    end_test.py RESULTS_DIR END_DIR out.png out.md

RESULTS_DIR: the results root (research/kagome gapped/results); the x = 0 states are the D = 2400 runs of
2026-11-23_kagome-gap (start B: yc8_56_D2400_startB_[st]_*.json, random: yc8_56_D2400_4680329.json).
END_DIR: the stage4.py `new` outputs end56p25_*_Sz{s}K{k}{start}.json and end56m25_*... (one run per file).

Per x and start: energies, gaps to the singlet of the same start, the K = 0 - K = 1 margin; the Hellmann-Feynman slope
dE/dx at x = 0 (energy of the changed rows: ring 0, the rows from ring 0 to layer 1, from the last layer to the last ring,
the last ring) against the finite-difference slope [E(+x) - E(-x)]/2x; the ring-row energies of the singlet (energy per
bond in each ring; ring 2 is the central ring); the triplet layer S_z with the four end layers, the central half and the
central three layers against their uniform shares.

Figure: (a) gap against x, K = 1 and K = 0, both starts, with the Hellmann-Feynman tangent at x = 0; (b), (c) signed
<S_z> per site of the triplets K = 1 and K = 0 at x = -0.25, 0, +0.25 (start B); (d) energy per bond in each ring of the
singlet (the bond pattern) at the three x."""
import sys, json, glob, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})
res, endd, out, md = sys.argv[1:5]
C, LX = 4, 5; XS = (-0.25, 0.0, 0.25); TAG = {-0.25: 'm25', 0.25: 'p25'}
SECT = ((0, 0), (1, 1), (1, 0))


def one(pat, sz, k):
    f = sorted(glob.glob(pat)); rr = [r for g in f for r in json.load(open(g))['runs'] if r['Sz'] == sz and r['K'] == k]
    assert len(rr) == 1, (pat, sz, k, len(rr))
    return rr[0]


def get(x, start, sz, k):
    if x == 0.0:
        pat = os.path.join(res, '2026-11-23_kagome-gap', 'yc8_56_D2400_startB_[st]_*.json' if start == 'B' else 'yc8_56_D2400_4680329.json')
    else:
        pat = os.path.join(endd, f'end56{TAG[x]}_*_Sz{sz}K{k}{start}.json')
    return one(pat, sz, k)


def end_rows(r, x):
    """Sum over the changed rows of <S_i.S_j> (row energy / (1 + x))."""
    return sum(q['E'] for q in r['rows'] if (q['kind'] == 'ring' and q['ring'] in (0, LX-1)) or (q['kind'] == 'out' and q['ring'] == 0)
               or (q['kind'] == 'in' and q['ring'] == LX-1))/(1 + x)


size = np.array([2*C if l % 2 == 0 else C for l in range(2*LX-1)]); N = size.sum()
W = dict(end=(slice(0, 4), slice(-4, None)), half=slice(2, 7), c3=slice(3, 6))
U = {k: size[w[0] if isinstance(w, tuple) else w].sum()/N for k, w in W.items()}
D = {(x, s, sz, k): get(x, s, sz, k) for x in XS for s in ('B', 'random') for sz, k in SECT}
L = ['| x | start | E singlet | E K=1 | E K=0 | gap K=1 | gap K=0 | K0 - K1 | closings s / K1 / K0 | discarded (last sweep) max |', '|---|---|---|---|---|---|---|---|---|---|']
for x in XS:
    for s in ('B', 'random'):
        e = {sk: D[(x, s) + sk]['E'] for sk in SECT}; g1, g0 = e[(1, 1)] - e[(0, 0)], e[(1, 0)] - e[(0, 0)]
        cl = ' / '.join(str(D[(x, s) + sk].get('closing_sweeps', '')) for sk in SECT)
        dw = max(D[(x, s) + sk].get('discarded_last', np.nan) or np.nan for sk in SECT)
        L.append(f'| {x:+.2f} | {s} | {e[(0, 0)]:.8f} | {e[(1, 1)]:.8f} | {e[(1, 0)]:.8f} | {g1:.6f} | {g0:.6f} | {g0 - g1:+.6f} | {cl} | {dw:.1e} |')
L += ['', '| start | state | dE/dx at 0 (Hellmann-Feynman) | [E(+) - E(-)]/0.5 | [E(+) - 2E(0) + E(-)]/0.0625 |', '|---|---|---|---|---|']
for s in ('B', 'random'):
    for sz, k in SECT:
        hf = end_rows(D[(0.0, s, sz, k)], 0.0); ep, e0, em = (D[(x, s, sz, k)]['E'] for x in (0.25, 0.0, -0.25))
        L.append(f'| {s} | S_z={sz} K={k} | {hf:+.5f} | {(ep - em)/0.5:+.5f} | {(ep - 2*e0 + em)/0.0625:+.4f} |')
    hf = {sk: end_rows(D[(0.0, s) + sk], 0.0) for sk in SECT}
    L.append(f'| {s} | gap K=1, K=0 | {hf[(1, 1)] - hf[(0, 0)]:+.5f}, {hf[(1, 0)] - hf[(0, 0)]:+.5f} | '
             + ', '.join(f'{((D[(0.25, s) + sk]["E"] - D[(0.25, s, 0, 0)]["E"]) - (D[(-0.25, s) + sk]["E"] - D[(-0.25, s, 0, 0)]["E"]))/0.5:+.5f}' for sk in ((1, 1), (1, 0))) + ' | |')
L += ['', '| x | start | state | 4 end layers L / R (unif) | central half (unif) | central 3 (unif) | peak layers | ring rows per bond (singlet: bond pattern) |', '|---|---|---|---|---|---|---|---|']
for x in XS:
    for s in ('B', 'random'):
        for sz, k in SECT:
            r = D[(x, s, sz, k)]; z = np.array(r['layer_sz']); rings = [q['E']/(2*C)/((1 + x) if q['ring'] in (0, LX-1) else 1) for q in r['rows'] if q['kind'] == 'ring']
            prof = (f'{z[:4].sum():.3f} / {z[-4:].sum():.3f} ({U["end"]:.3f}) | {z[W["half"]].sum():.3f} ({U["half"]:.3f}) | {z[W["c3"]].sum():.3f} ({U["c3"]:.3f}) | '
                    f'{sorted(np.argsort(z)[-2:].tolist())}') if sz else ' | | | '
            L.append(f'| {x:+.2f} | {s} | S_z={sz} K={k} | {prof} | ' + ' '.join(f'{v:+.4f}' for v in rings) + ' |')
open(md, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

fig, ax = plt.subplots(1, 4, figsize=(14, 3.2), constrained_layout=True); col = {-0.25: '#6baed6', 0.0: '#252525', 0.25: '#de2d26'}
for k, c in ((1, '#a50f15'), (0, '#2171b5')):
    for s, mk in (('B', 's'), ('random', 'o')):
        g = [D[(x, s, 1, k)]['E'] - D[(x, s, 0, 0)]['E'] for x in XS]
        ax[0].plot(XS, g, mk + '-', color=c, mfc=c if s == 'B' else 'white', label=f'$K={k}$, start {s}')
    t = end_rows(D[(0.0, 'B', 1, k)], 0) - end_rows(D[(0.0, 'B', 0, 0)], 0); g0 = D[(0.0, 'B', 1, k)]['E'] - D[(0.0, 'B', 0, 0)]['E']
    ax[0].plot([-0.3, 0.3], [g0 - 0.3*t, g0 + 0.3*t], ':', color=c, lw=0.8)
ax[0].set_xlabel('end-bond change $x$'); ax[0].set_ylabel('gap to the singlet ($J$)'); ax[0].legend(fontsize=7)
pos = (np.arange(2*LX-1) - (2*LX-2)/2)/2
for a, k in ((ax[1], 1), (ax[2], 0)):
    for x in XS:
        a.plot(pos, np.array(D[(x, 'B', 1, k)]['layer_sz'])/size, 's-', color=col[x], label=f'$x={x:+.2f}$')
    a.axhline(0, color='0.75', lw=0.6, zorder=0); a.set_xlabel('position from the middle (rings)'); a.set_ylabel(rf'$\langle S_z\rangle$ per site, triplet $K={k}$'); a.legend(fontsize=7)
for x in XS:
    r = D[(x, 'B', 0, 0)]; rings = [q['E']/(2*C)/((1 + x) if q['ring'] in (0, LX-1) else 1) for q in r['rows'] if q['kind'] == 'ring']
    ax[3].plot(np.arange(LX) - (LX-1)/2, rings, 'o-', color=col[x], label=f'$x={x:+.2f}$')
ax[3].set_xlabel('ring from the middle'); ax[3].set_ylabel(r'$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$ per ring bond, singlet'); ax[3].legend(fontsize=7)
for a, l in zip(ax, 'abcd'):
    a.text(-0.2, 1.03, f'({l})', transform=a.transAxes, fontsize=10)
fig.savefig(out, dpi=200); print('wrote', out)
