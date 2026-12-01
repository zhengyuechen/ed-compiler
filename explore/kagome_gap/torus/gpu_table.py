#!/usr/bin/env python3
"""Kagome gap stage 6: the 48-site torus runs of our GPU layer DMRG (torus_gpu.py ladder), by momentum sector and bond
dimension, against the exact ground state and the published M-point candidate.

    gpu_table.py RESULTS_DIR      reads gpu/*.json, writes gpu48.md and gpu48.png

Per run: S_z, K (momentum along a1 in units of 2 pi / 4), seed, start (a saved state or random), and per D the lowest
closing-sweep energy, the last change and the seconds per closing sweep.  Per (S_z, K, D) the lowest over runs and the
spread over the runs that started at random (several seeds).  Gaps at equal D: E(S_z=1, K) - E(S_z=0, K=0) of this engine,
and E(S_z=1, K) - E0(exact) with the exact ground state -21.057787063 (Laeuchli et al. 2019).  Figure: (a) E(S_z=1, K)
against 1/D with the published M-point candidate (K = 0 and 2 contain M points); (b) the same for S_z = 0, K = 0 with the
exact ground state."""
import sys, os, json, glob
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.0, 'lines.markersize': 4, 'legend.frameon': False})
R = sys.argv[1]; E0x, EM, EG = -21.057787063, -20.889569935, -20.882732807
# The 16 momenta of the torus by K (= k1 x 4): K = 0 holds Gamma, one M point and two Sigma points (Gamma-M midpoints); K = 1 (and 3)
# two Sigma and two Lambda points (3/4 of the way from Gamma to K); K = 2 two M and two Lambda points.  The published ED (Laeuchli,
# Sudan, Moessner 2019, appendix table) has every even-spin sector, so the lowest S_z = 0 energy of every K is known:
EX0 = {0: (-21.057787063, 'Gamma'), 1: (-21.005970, 'Sigma'), 2: (-20.997096022, 'M')}
# odd spin: only Gamma and M were computed; the lowest S_z = 1 energy is known to be <= the M level for K = 0 and K = 2, unknown for K = 1.
runs = []
for f in sorted(glob.glob(os.path.join(R, 'gpu', '*.json'))):
    d = json.load(open(f))
    if 'steps' not in d or d.get('N') != 48:
        continue
    seed = 'start ' + os.path.basename(d['start']) if 'start' in d else os.path.basename(f).split('seed')[-1].replace('.json', '') if 'seed' in os.path.basename(f) else '0'
    for s in d['steps']:
        runs.append(dict(file=os.path.basename(f), sz=d['sz'], K=d['K'], seed=seed, random='start' not in d, D=s['D'], E=s['E'], last=s['last_change'], sec=s['seconds_per_closing_sweep'], closing=s['closing']))
L = ['Our layer DMRG on the GPU (DMRGFar3), 48-site torus (4,0),(0,4).  K = momentum along a1 in units of 2 pi / 4.  E = lowest energy of the closing sweeps at that D.', '',
     '| S_z | K | D | run (seed or start) | E | last change | closing sweeps | s per closing sweep |', '|---|---|---|---|---|---|---|---|']
for r in sorted(runs, key=lambda r: (r['sz'], r['K'], r['D'], r['E'])):
    L.append(f"| {r['sz']} | {r['K']} | {r['D']} | {r['seed']} | {r['E']:.6f} | {r['last']:+.1e} | {r['closing']} | {r['sec']:.1f} |")
best = {}
for r in runs:
    k = (r['sz'], r['K'], r['D']); best.setdefault(k, []).append(r)
L += ['', 'Lowest over runs, spread over the random starts, and the comparison with the exact energies (gap of this engine = E(S_z=1, K) - E(S_z=0, K=0) at the same D):', '',
      '| S_z | K | D | runs | lowest E | spread over random starts | E - exact ground state | E - exact lowest S_z = 0 level of this K (S_z = 0) or published M-point candidate (S_z = 1) | gap of this engine |', '|---|---|---|---|---|---|---|---|---|']
for k in sorted(best):
    rs = best[k]; lo = min(r['E'] for r in rs); rnd = [r['E'] for r in rs if r['random']]; sp = (max(rnd) - min(rnd)) if len(rnd) > 1 else float('nan')
    g = best.get((0, 0, k[2])); gap = lo - min(r['E'] for r in g) if (k[0] == 1 and g) else None
    L.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {lo:.6f} | {'' if np.isnan(sp) else f'{sp:.4f}'} | {lo - E0x:+.4f} | {f'{lo - EM:+.4f} (M)' if k[0] == 1 else (f'{lo - EX0[k[1]][0]:+.4f} ({EX0[k[1]][1]})' if k[1] in EX0 else '')} | {'' if gap is None else f'{gap:.4f}'} |")
open(os.path.join(R, 'gpu48.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), constrained_layout=True); col = {0: '#08519c', 1: '#a50f15', 2: '#238b45'}; H = {}
for k in sorted(best):
    sz, K, D = k
    if D < 1000:
        continue
    a = ax[0] if sz == 1 else ax[1]
    for r in best[k]:
        a.plot([1/D], [r['E']], 'o' if r['random'] else 's', color=col[K], mfc=col[K] if r['random'] else 'white', ms=3.5)
for K_ in col:
    H[f'K = {K_}'], = ax[0].plot([], [], 'o', color=col[K_])
H['random start'], = ax[0].plot([], [], 'o', color='0.4'); H['continued from a saved state'], = ax[0].plot([], [], 's', color='0.4', mfc='white')
H['published M-point candidate (in K = 0 and 2)'] = ax[0].axhline(EM, color='0.2', ls='--', lw=0.8); H['published Gamma triplet (K = 0)'] = ax[0].axhline(EG, color='0.6', ls=':', lw=0.8)
for K_, (e_, nm_) in EX0.items():
    ax[1].axhline(e_, color=col[K_], ls='--', lw=0.8)
H['exact lowest S_z = 0 level of the sector (b)'], = ax[1].plot([], [], '--', color='0.4', lw=0.8)
ticks = [1/4000, 1/3000, 1/2000, 1/1000]
for a, s, yl in zip(ax, 'ab', ('E(S_z = 1) (J)', 'E(S_z = 0) (J)')):
    a.set_xticks(ticks); a.set_xticklabels(['4000', '', '2000', '1000']); a.set_xlim(0, 1.15e-3); a.set_xlabel('D (axis linear in 1/D; unlabelled tick: 3000)'); a.set_ylabel(yl)
    a.text(-0.22, 1.02, f'({s})', transform=a.transAxes, fontsize=10)
fig.legend(list(H.values()), list(H.keys()), loc='outside lower center', ncol=4, fontsize=6.5)
fig.savefig(os.path.join(R, 'gpu48.png'), dpi=200); print('wrote', os.path.join(R, 'gpu48.png'))
