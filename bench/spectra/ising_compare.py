#!/usr/bin/env python3
"""First-order theory (ising_eff.py) against the full XXZ model: specific heat at fixed T/alpha and the lowest levels.

    ising_compare.py <out.json> --fig out.png --eff eff_small.json[,more.json] [--lowk lowk_24n.json,...]
                     <label>:<alpha>:<thermo files or globs> ...

Per item: C/N of the full model (FTLM files of thermo_run.py) on the grid T = alpha tau, next to the first-order curve
C_1(tau) of the same torus; the largest difference for tau <= tau_max = 0.12/alpha (below T = 0.12 the configurations
with a triangle of three equal spins, gap of order 1, carry no weight) and the values at the first-order maximum.
With --lowk: gaps (E_k - E0)/alpha of the full model next to the first-order gaps, momentum by momentum."""
import sys, os, json, glob, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'bench', 'ftlm'))
sys.path.insert(0, _HERE)
import numpy as np
import xxz_post as xp_

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('items', nargs='*'); ap.add_argument('--fig', default=''); ap.add_argument('--eff', required=True)
ap.add_argument('--lowk', default=''); ap.add_argument('--panels', default='')
a = ap.parse_args()
eff = {}
for f in a.eff.split(','):
    for r in json.load(open(f)):
        eff[r['label']] = r
res = dict(curves=[], gaps=[])
for it in a.items:
    label, alpha, pats = it.split(':', 2); alpha = float(alpha)
    files = sorted(f for p in pats.split(',') for f in glob.glob(p)); assert files, it
    r = eff[label]; tau = np.array(r['tau']); C1 = np.array(r['C'])
    c = xp_.curve(files, alpha*tau)
    sel = (tau <= 0.12/alpha) & (alpha*tau >= 0.02)
    i1 = int(np.argmax(np.where(tau >= 0.06, C1, 0)))
    j = int(np.argmax(np.abs(c['C']-C1)*sel))
    rec = dict(label=label, N=r['N'], alpha=alpha, tau=tau.tolist(), C=c['C'].tolist(), dC=c['dC'].tolist(), tau_peak=float(tau[i1]), C1_peak=float(C1[i1]),
               C_at_peak=float(c['C'][i1]), max_diff=float(abs(c['C'][j]-C1[j])), tau_max_diff=float(tau[j]),
               E0_over=float((c['E0']+r['N']/6)/alpha), eps0=r['eps0'])
    res['curves'].append(rec)
    print(f"{label:>4} alpha = {alpha:<5}: first-order maximum (tau >= 0.06) {rec['C1_peak']:.4f} at tau = {rec['tau_peak']:.3f}; full model there {rec['C_at_peak']:.4f}; "
          f"largest difference for 0.02/alpha <= tau <= 0.12/alpha: {rec['max_diff']:.4f} at tau = {rec['tau_max_diff']:.3f}; (E0 + N/6)/alpha = {rec['E0_over']:.4f} (first order {r['eps0']:.4f})")
for f in [x for x in a.lowk.split(',') if x]:
    d = json.load(open(f))
    r = next(v for v in eff.values() if v['cluster'] == d['cluster'])
    first = {tuple(round(x, 3) for x in k): g for g, k, _ in r['Sz0_gaps']}
    for run in d['runs']:
        rows = sorted(((m['gaps_over_alpha'][0], tuple(round(x, 3) for x in m['k_over_pi'])) for m in run['momenta']), key=lambda t: (first[t[1]], t[1]))
        res['gaps'].append(dict(label=r['label'], alpha=run['alpha'], eps0=run['eps0'], rows=[[list(k), g, first[k]] for g, k in rows]))
        print(f"{r['label']:>4} alpha = {run['alpha']:<5}: (E0 + N/6)/alpha = {run['eps0']:.4f} ({r['eps0']:.4f});  gaps/alpha (first order): "
              + ', '.join(f'{g:.4f} ({first[k]:.4f})' for g, k in rows))
json.dump(res, open(a.out, 'w'))
if a.fig:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
                         'legend.fontsize': 7, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
    panels = a.panels.split(',') if a.panels else sorted({c['label'] for c in res['curves']}, key=lambda l: eff[l]['N'])
    alphas = sorted({c['alpha'] for c in res['curves']})
    cmap = plt.get_cmap('viridis'); col = {al: cmap(0.85*i/max(1, len(alphas)-1)) for i, al in enumerate(alphas)}
    fig, axs = plt.subplots(1, len(panels), figsize=(7.0, 2.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    handles = {}
    for ax, lab, letter in zip(np.atleast_1d(axs), panels, 'abcdefgh'):
        r = eff[lab]; tau = np.array(r['tau'])
        for c in sorted((c for c in res['curves'] if c['label'] == lab), key=lambda c: c['alpha']):
            ok = c['alpha']*tau >= 0.02
            handles[c['alpha']], = ax.plot(tau[ok], np.array(c['C'])[ok], '-', color=col[c['alpha']], lw=0.9)
        handles['first'], = ax.plot(tau, r['C'], '-', color='#111111', lw=1.1)
        ax.set_xscale('log'); ax.set_xlim(0.02, 3); ax.set_ylim(0, 0.21); ax.set_xlabel(r'$T/\alpha$')
        ax.tick_params(length=2.5, width=0.6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.text(0.05, 0.96, letter, transform=ax.transAxes, fontweight='bold', fontsize=9, va='top')
    np.atleast_1d(axs)[0].set_ylabel('$C/N$')
    fig.legend([handles['first']]+[handles[al] for al in alphas], ['first order']+[rf'$\alpha = {al:g}$' for al in alphas], loc='upper center',
               ncol=len(alphas)+1, bbox_to_anchor=(0.5, 1.06), handlelength=1.4, columnspacing=1.2, handletextpad=0.4)
    fig.savefig(a.fig, bbox_inches='tight')
    print('wrote', a.fig)
