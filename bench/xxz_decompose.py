#!/usr/bin/env python3
"""Where the specific heat comes from: C(T) of a thermo_run.py output split by S_z sector and, inside S_z = 0, by momentum.

    xxz_decompose.py <out.json> [--fig out.png] <label>=<file or glob>   or   <label>[short=x,y]=<file or glob>[,<file or glob>...] ...

For a partition of the levels into groups g (weights p_g = Z_g / Z, mean energies U_g, variances V_g inside the group)

    C T^2 = sum_g p_g V_g  +  sum_g p_g (U_g - U)^2 ,

exactly: the first sum is the specific heat made inside the groups, the second the part made by moving weight between
groups.  First the groups are the values of |S_z| (S_z and -S_z together).  Then the term of S_z = 0, p_0 V_0, is split
again in the same way over the momentum stars of the cluster: p_0 q_k V_k (inside one momentum) and
p_0 q_k (U_k - U_0)^2 (between momenta), q_k = Z_k / Z_0.  Everything per site, k_B = 1.
With [short=x,y] (a period of the torus two lattice constants long) the S_z = 0 term is also split into the two
families of momenta with phase 0 and pi along that period.
Also written: the lowest levels of S_z = 0 at every momentum (those every Lanczos chain of a block agrees on within
1e-7, or the exact ones of dense blocks) and the weight q_k."""
import sys, os, json, glob, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import thermo_post as tp


def groups(d):
    """[(M, momentum key, E array, w array)] over the records; weights include the star and, for M > 0, the factor 2."""
    out = []
    N = d.N
    for (nup, _), r in sorted(d.recs.items()):
        if not r['dim']:
            continue
        M = nup-N//2
        k = tuple(round(x % 2, 4) for x in r['k_over_pi'])
        f = 2.0 if M else 1.0
        if 'eigs' in r:
            out.append((M, k, np.array(r['eigs']), np.full(len(r['eigs']), f*r['mult'])))
            continue
        pairs = d._ritz(r)
        w0 = f*r['mult']*r['dim']/len(pairs)
        for E, p in pairs:
            out.append((M, k, E, w0*p))
    return out


def split(parts, T, E0):
    """parts: {key: (E, w)}.  Returns p, U, V per key and the totals at every temperature."""
    keys = sorted(parts)
    Z = np.zeros((len(keys), len(T))); U = np.zeros_like(Z); V = np.zeros_like(Z)
    for i, key in enumerate(keys):
        E, w = parts[key]
        for j, t in enumerate(T):
            b = w*np.exp(-(E-E0)/t); z = b.sum()
            Z[i, j] = z
            if z > 0:
                u = (b*E).sum()/z; U[i, j] = u; V[i, j] = (b*(E-u)**2).sum()/z
    p = Z/Z.sum(axis=0)
    Ut = (p*U).sum(axis=0)
    return keys, p, U, V, Ut


def analyse(files, T, short=None):
    d = tp.load(files, fix=True)
    g = groups(d); N = d.N
    E0 = min(E.min() for _, _, E, _ in g)
    def gather(sel, key):
        parts = {}
        for M, k, E, w in g:
            if sel(M, k):
                kk = key(M, k)
                if kk in parts:
                    parts[kk] = (np.concatenate([parts[kk][0], E]), np.concatenate([parts[kk][1], w]))
                else:
                    parts[kk] = (E, w)
        return parts
    Ms, p, U, V, Ut = split(gather(lambda M, k: True, lambda M, k: M), T, E0)
    inside = p*V/(T*T)/N; between = p*(U-Ut)**2/(T*T)/N
    ks, q, Uk, Vk, U0 = split(gather(lambda M, k: M == 0, lambda M, k: k), T, E0)
    p0 = p[Ms.index(0)]
    k_inside = p0*q*Vk/(T*T)/N; k_between = p0*q*(Uk-U0)**2/(T*T)/N
    assert np.allclose(k_inside.sum(axis=0)+k_between.sum(axis=0), inside[Ms.index(0)], rtol=1e-9, atol=1e-12)
    # lowest levels of S_z = 0 by momentum (converged in every chain, or exact)
    low = {}
    for (nup, _), r in sorted(d.recs.items()):
        if nup != N//2 or not r['dim']:
            continue
        k = tuple(round(x % 2, 4) for x in r['k_over_pi'])
        if 'eigs' in r:
            ev = sorted(r['eigs'])[:12]
        else:
            pairs = d._ritz(r); ev = []
            for x in pairs[0][0][:40]:
                if all(np.abs(E-x).min() < 1e-7 for E, _ in pairs[1:]) and not (ev and abs(x-ev[-1]) < 1e-7):
                    ev.append(float(x))
        low.setdefault(k, []).extend((float(x)-E0, r['irrep'], r['flip']) for x in ev)
    low = {k: sorted(v)[:12] for k, v in low.items()}
    mult = {}
    for (nup, _), r in d.recs.items():
        mult[tuple(round(x % 2, 4) for x in r['k_over_pi'])] = r['mult']
    C = (inside.sum(axis=0)+between.sum(axis=0))
    fam = None
    if short is not None:
        # two families of momenta: phase 0 or pi along the period `short` (two lattice constants long)
        odd = np.array([abs(((short[0]*k[0]+short[1]*k[1]) % 2)-1) < 1e-6 for k in ks])
        fam = {}
        tot_between = np.zeros(len(T))
        for name, sel in (('even', ~odd), ('odd', odd)):
            qF = q[sel].sum(axis=0)
            UF = (q[sel]*Uk[sel]).sum(axis=0)/np.where(qF > 0, qF, 1.0)
            ins = k_inside[sel].sum(axis=0)+(p0*q[sel]*(Uk[sel]-UF)**2/(T*T)/N).sum(axis=0)
            tot_between += p0*qF*(UF-U0)**2/(T*T)/N
            fam[name] = dict(q=qF.tolist(), inside=ins.tolist(), momenta=[list(k) for k, o in zip(ks, sel) if o])
        fam['between'] = tot_between.tolist()
        assert np.allclose(np.array(fam['even']['inside'])+np.array(fam['odd']['inside'])+tot_between, inside[Ms.index(0)], rtol=1e-9, atol=1e-12)
    return dict(N=N, E0=float(E0), M=Ms, C=C.tolist(), inside_M=inside.tolist(), between_M=between.tolist(), p_M=p.tolist(),
                k=[list(k) for k in ks], star={str(list(k)): mult[k] for k in ks}, inside_k=k_inside.tolist(), between_k=k_between.tolist(),
                q_k=q.tolist(), low={str(list(k)): v for k, v in low.items()}, families=fam)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('items', nargs='+'); ap.add_argument('--fig', default='')
    ap.add_argument('--T', default='0.008:1.5:260')
    a = ap.parse_args()
    lo, hi, n = a.T.split(':'); T = np.geomspace(float(lo), float(hi), int(n))
    res = {}
    for it in a.items:
        if '[' in it.split('=')[0]:                         # label[short=x,y]=files: a period of two lattice constants
            head, pats = it.split(']=', 1)
            label, opt = head.split('[')
            short = [int(x) for x in opt.split('=')[1].split(',')]
        else:
            (label, pats), short = it.split('=', 1), None
        files = sorted(f for p in pats.split(',') for f in glob.glob(p))
        assert files, it
        res[label] = analyse(files, T, short)
        r = res[label]
        print(f"{label}: N = {r['N']}, E0 = {r['E0']:.9f}")
        for t in (0.02, 0.03, 0.044, 0.06, 0.1, 0.2):
            j = int(np.argmin(np.abs(T-t)))
            im = np.array(r['inside_M'])[:, j]; bm = np.array(r['between_M'])[:, j]
            ik = np.array(r['inside_k'])[:, j]; bk = np.array(r['between_k'])[:, j]
            print(f"  T = {T[j]:.4f}: C/N = {r['C'][j]:.4f} = inside |S_z| = 0, 1, 2, 3+: " + ', '.join(f'{x:.4f}' for x in list(im[:3])+[im[3:].sum()])
                  + f"; between S_z sectors {bm.sum():.4f} | S_z = 0 part {im[0]:.4f} = inside momenta {ik.sum():.4f} + between momenta {bk.sum():.4f}"
                  + (f" | families: even {r['families']['even']['inside'][j]:.4f}, odd {r['families']['odd']['inside'][j]:.4f}, between the two {r['families']['between'][j]:.4f}, weight of the odd family {r['families']['odd']['q'][j]:.3f}" if r['families'] else ''))
    json.dump(dict(T=T.tolist(), tori=res), open(a.out, 'w'))
    print('wrote', a.out)
    if a.fig:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
                             'legend.fontsize': 7, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.linewidth': 0.6})
        labels = list(res)
        fig, axs = plt.subplots(2, len(labels), figsize=(3.4*len(labels), 4.6), sharex=True, sharey='row', gridspec_kw=dict(hspace=0.12, wspace=0.08))
        axs = np.atleast_2d(axs).reshape(2, len(labels))
        cm = plt.get_cmap('viridis'); grey = '#b8b8b8'
        letters = iter('abcdefgh')
        for ci, lab in enumerate(labels):
            r = res[lab]
            im = np.array(r['inside_M']); bm = np.array(r['between_M']).sum(axis=0)
            ax = axs[0, ci]
            stack = [im[0], im[1], im[2], im[3:].sum(axis=0), bm]
            names = ['$S_z = 0$', r'$|S_z| = 1$', r'$|S_z| = 2$', r'$|S_z| \geq 3$', 'between sectors']
            cols = [cm(0.05), cm(0.35), cm(0.6), cm(0.85), grey]
            base = np.zeros_like(T)
            for y, nm, cc in zip(stack, names, cols):
                ax.fill_between(T, base, base+y, color=cc, lw=0, label=nm)
                base = base+y
            ax.plot(T, r['C'], '-', color='#111111', lw=0.8)
            ax = axs[1, ci]
            ik = np.array(r['inside_k']); bk = np.array(r['between_k']).sum(axis=0)
            order = np.argsort(-ik.max(axis=1))
            base = np.zeros_like(T)
            for n_, i in enumerate(order):
                k = r['k'][i]
                ax.fill_between(T, base, base+ik[i], color=plt.get_cmap('tab10')(n_ % 10), lw=0,
                                label=f"({k[0]:g}, {k[1]:g})" if n_ < 8 else None)
                base = base+ik[i]
            ax.fill_between(T, base, base+bk, color=grey, lw=0, label='between momenta')
            ax.plot(T, im[0], '-', color='#111111', lw=0.8)
            ax.set_xlabel('$T$')
        for ax in axs.ravel():
            ax.set_xscale('log'); ax.set_xlim(T[0], T[-1]); ax.set_ylim(0, None)
            ax.tick_params(length=2.5, width=0.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.text(0.03, 0.95, next(letters), transform=ax.transAxes, fontweight='bold', fontsize=9, va='top')
        axs[0, 0].set_ylabel('$C/N$ by $S_z$ sector'); axs[1, 0].set_ylabel('$S_z = 0$ part by momentum')
        axs[0, -1].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), handlelength=1.0, labelspacing=0.25)
        for ci in range(len(labels)):
            axs[1, ci].legend(loc='upper right', handlelength=1.0, labelspacing=0.2, ncol=2, columnspacing=0.8, title=r'momentum$/\pi$',
                              title_fontsize=7)
        fig.savefig(a.fig, bbox_inches='tight')
        print('wrote', a.fig)
