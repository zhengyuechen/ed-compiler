#!/usr/bin/env python3
"""Specific heat of the XXZ kagome model against the anisotropy on several tori: features of C(T) and a figure.

    xxz_post.py <out.json> [--fig out.png --top l1,l2,l3 --bottom l4,l5,l6] <label>:<A1x,A1y,A2x,A2y>:<alpha>:<files or globs, comma separated> ...

Model: H = sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)], temperatures in units of the S^z S^z coupling (the
convention of Popp, Ramirez and Syzranov 2025).  Files are outputs of thermo_run.py (levels with exact weights where
every chain of a block has converged, thermo_post.py --fix).  A torus is given by its two periods in lattice
coordinates; 'period' is the length of its shortest period in lattice constants.  For every curve:
  main maximum (T_h, C_h);
  every local maximum of C below it (temperature, height);
  the drop: the largest value of C(T1) - min_{T1 < T < T_h} C(T) over the local maxima T1 >= 0.02 (how far C falls
    after a low-temperature maximum before it rises to the main one), with T_star = T1, C_star = C(T1), the position
    and value of that minimum (T_d, C_d) and the entropy there; 0.02 is the lowest temperature at which the curves
    were checked against the number of Lanczos steps;
  the entropy per site at T = 0.05, 0.1, 0.2, 0.3;
  the difference of the two halves of the random vectors at these points (statistical error).
A drop smaller than the half difference is not resolved ('resolved': false)."""
import sys, os, json, glob, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import thermo_post as tp

S_ISING = 0.50183        # ground-state entropy per site of the kagome Ising antiferromagnet (Kano and Naya 1953)
T_RELIABLE = 0.02


def shortest_period(vec):
    """Length of the shortest period of the torus with periods (A1x, A1y), (A2x, A2y) in lattice coordinates
    (lattice vectors of unit length at 60 degrees), and the number of sites of the kagome cluster."""
    a = [int(v) for v in vec.split(',')]
    best = min(math.sqrt(x*x+y*y+x*y) for m in range(-4, 5) for n in range(-4, 5) if (m, n) != (0, 0)
               for x, y in [(m*a[0]+n*a[2], m*a[1]+n*a[3])])
    return best, 3*abs(a[0]*a[3]-a[1]*a[2])


def curve(files, T):
    d = tp.load(files, fix=True)
    full, E0 = d.thermo(T, 0.0)
    a, _ = d.thermo(T, 0.0, 0); b, _ = d.thermo(T, 0.0, 1)
    return dict(C=full['C'], S=full['S'], dC=0.5*np.abs(a['C']-b['C']), dS=0.5*np.abs(a['S']-b['S']), E0=E0, N=d.N,
                ln_weight=d.summary()['ln_total_weight_per_site'], blocks=len(d.recs))


def features(T, c, Tfix=(0.05, 0.1, 0.2, 0.3)):
    C, S, dC = c['C'], c['S'], c['dC']
    mx = [i for i in range(1, len(T)-1) if C[i] > C[i-1] and C[i] >= C[i+1]]
    ih = max(mx, key=lambda i: C[i] if T[i] > 0.15 else -1)
    out = dict(T_h=float(T[ih]), C_h=float(C[ih]), T_star=None, drop=0.0, resolved=False)
    for t in Tfix:
        j = int(np.argmin(np.abs(T-t)))
        out[f'S_{t}'] = float(S[j]); out[f'dS_{t}'] = float(c['dS'][j])
    out['maxima'] = [[float(T[i]), float(C[i])] for i in mx if i < ih]
    best = None
    for i in mx:
        if i >= ih or T[i] < T_RELIABLE:
            continue
        j = i+int(np.argmin(C[i:ih+1]))
        if best is None or C[i]-C[j] > best[0]:
            best = (C[i]-C[j], i, j)
    if best is not None:
        drop, i, j = best
        out.update(T_star=float(T[i]), C_star=float(C[i]), dC_star=float(dC[i]), T_d=float(T[j]), C_d=float(C[j]),
                   S_d=float(S[j]), drop=float(drop), resolved=bool(drop > max(dC[i], dC[j])))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('items', nargs='+'); ap.add_argument('--fig', default='')
    ap.add_argument('--T', default='0.004:3:700')
    ap.add_argument('--top', default='', help='labels of the three tori of the first row of the figure')
    ap.add_argument('--bottom', default='', help='labels of the three tori of the second row')
    a = ap.parse_args()
    lo, hi, n = a.T.split(':'); T = np.geomspace(float(lo), float(hi), int(n))
    res = []
    for it in a.items:
        label, vec, alpha, pats = it.split(':', 3)
        files = sorted(f for p in pats.split(',') for f in glob.glob(p))
        assert files, it
        c = curve(files, T)
        per, N = shortest_period(vec)
        assert N == c['N'], (it, N, c['N'])
        assert abs(c['ln_weight']-math.log(2)) < 1e-5, (it, c['ln_weight'])     # exact to 1e-12 before the weights of converged levels are replaced
        f = features(T, c)
        res.append(dict(label=label, N=N, periods=vec, period=per, alpha=float(alpha), files=[os.path.basename(x) for x in files],
                        blocks=c['blocks'], E0=c['E0'], **f, C=c['C'].tolist(), S=c['S'].tolist(), dC=c['dC'].tolist()))
        g = lambda k, fmt='.4f': format(f[k], fmt) if f.get(k) is not None else '-'
        print(f"{label:>4} (N = {N}, period {per:.2f}), alpha = {float(alpha):<5}: main {g('T_h', '.3f')} / {g('C_h')};  low maximum {g('T_star')} / {g('C_star')} "
              f"(+- {g('dC_star')}), then minimum {g('T_d')} / {g('C_d')}: drop {f['drop']:.4f}{'' if f['resolved'] else ' (not resolved)'};  "
              f"S(0.05) {f['S_0.05']:.4f}, S(0.2) {f['S_0.2']:.4f};  maxima " + ', '.join(f'{t:.4f}:{cc:.3f}' for t, cc in f['maxima']))
    json.dump(dict(T=T.tolist(), S_ising=S_ISING, curves=res), open(a.out, 'w'))
    print('wrote', a.out)
    if a.fig:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
                             'legend.fontsize': 7, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
        rows = [a.top.split(','), a.bottom.split(',')]
        shown = [l for r in rows for l in r]
        alphas = sorted({r['alpha'] for r in res if r['label'] in shown})
        cmap = plt.get_cmap('viridis'); col = {al: cmap(0.92*i/max(1, len(alphas)-1)) for i, al in enumerate(alphas)}
        fig = plt.figure(figsize=(7.0, 6.9))
        gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.3)
        letters = iter('abcdefghi')
        def style(ax, letter):
            ax.tick_params(length=2.5, width=0.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.text(0.04, 0.96, letter, transform=ax.transAxes, fontweight='bold', fontsize=9, va='top')
        handles = {}
        for ri, labs in enumerate(rows):
            for ci, lab in enumerate(labs):
                ax = fig.add_subplot(gs[ri, ci])
                for r in sorted((r for r in res if r['label'] == lab), key=lambda r: r['alpha']):
                    handles[r['alpha']], = ax.plot(T, r['C'], '-', color=col[r['alpha']], lw=0.9)
                ax.set_xscale('log'); ax.set_xlim(0.006, 3); ax.set_ylim(0, 0.21)
                if ci == 0:
                    ax.set_ylabel('$C/N$')
                style(ax, next(letters))
        fig.legend([handles[al] for al in alphas], [f'{al:g}' for al in alphas], loc='upper center', ncol=len(alphas)+1,
                   bbox_to_anchor=(0.5, 0.935), handlelength=1.4, columnspacing=1.0, handletextpad=0.4, title=r'$\alpha$', title_fontsize=7)
        # third row: all tori at one anisotropy; grey = tori with a period of two lattice constants, colours = without
        narrow = sorted({(r['N'], r['label']) for r in res if r['label'] in shown and r['period'] < 2.01})
        wide = sorted({(r['N'], r['label']) for r in res if r['label'] in shown and r['period'] >= 2.01})
        sty = {}
        for (N, lab), ls in zip(narrow, ('-', '--', ':', '-.')):
            sty[lab] = dict(color='#9a9a9a', ls=ls, lw=0.9)
        for (N, lab), cc in zip(wide, ('#2471a3', '#c0392b', '#111111')):
            sty[lab] = dict(color=cc, ls='-', lw=1.0)
        def overlay(ax, alpha, key):
            for lab in [l for _, l in narrow]+[l for _, l in wide]:
                rr = [r for r in res if r['label'] == lab and abs(r['alpha']-alpha) < 1e-9]
                if rr:
                    ax.plot(T, rr[0][key], label=f"{rr[0]['N']} ({rr[0]['period']:.1f})", **sty[lab])
            ax.set_xscale('log'); ax.set_xlim(0.006, 3); ax.set_xlabel('$T$')
        ax = fig.add_subplot(gs[2, 0]); overlay(ax, 1.0, 'C'); ax.set_ylim(0, 0.21); ax.set_ylabel('$C/N$'); style(ax, next(letters))
        ax = fig.add_subplot(gs[2, 1]); overlay(ax, 0.4, 'C'); ax.set_ylim(0, 0.21); style(ax, next(letters))
        ax = fig.add_subplot(gs[2, 2]); overlay(ax, 1.0, 'S'); ax.set_ylim(0, 0.7); ax.set_ylabel('$S/N$'); style(ax, next(letters))
        ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9), handlelength=2.0, title='sites (shortest period)', title_fontsize=7,
                  labelspacing=0.25)
        fig.savefig(a.fig, bbox_inches='tight')
        print('wrote', a.fig)
