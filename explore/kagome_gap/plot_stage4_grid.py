#!/usr/bin/env python3
"""Kagome gap stage 4: one spatial figure for every YC8 branch (rows = lengths, columns = K = 0, K = 1), the gap of each
branch against the number of rings, and the table of the spatial measures.

    plot_stage4_grid.py SPEC.json profiles.png gaps.png out.md

SPEC.json: {"base": results folder, "entries": [...]}, one entry per state:
    {"N": 104, "K": 1, "D": 2400, "role": "main", "src": "ritz", "file": ".../bl_K1.json", "level": 0, "keep": null,
     "E_singlet": -45.954155, "note": "..."}
    {"N": 80, "K": 1, "D": 2400, "role": "main", "src": "run", "file": ".../n80_K1_C_*.json", "Sz": 1, "name": "",
     "E_singlet": -35.4425645, "provisional": true, "note": "..."}
src = run: the run with S_z = Sz and K of a stage-4 / kg_run2 output (and `name` in its name); src = ritz: one level of
a saved subspace (`keep` restricts the subspace to some of its states).  role: main = the lowest branch at D = 2400
(solid line, filled symbols; filled point in the gap figure), d3200 = the D = 3200 result (dashed, open symbols; open
point), thin = a further state (thin grey line; not in the gap figure), track = a state reached from a lengthened
shorter-cylinder state (green triangles; not in the gap figure), table = table only.  provisional = not
converged (crosses in the gap figure).  E_singlet = the lowest known singlet at the same length and D.

profiles.png: signed <S_z> per site (layer total / layer size; rings have 8 sites, the layers between rings 4) against
the position from the middle of the cylinder in rings.  Grey bands: the fixed end regions (first and last four layers,
24 spins each); blue band: the central 32 spins (five layers).  gaps.png: E - E_singlet against the number of rings,
K = 0 and K = 1 (and K = 2 where the spec has entries; K = 2 has no column in profiles.png).

out.md, per entry: energy, gap, net S_z of the central 32 spins with its uniform share 32 / N, net S_z of the left and
of the right end region with the uniform share 24 / N, the two layers with the largest S_z and their distance from the
nearer end in layers, the largest left-right difference of the layer S_z; then the layer profiles."""
import sys, json, os, glob
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})
spec = json.load(open(sys.argv[1])); out, outg, md = sys.argv[2:5]; base = spec['base']; C = 4


def one(pat):
    f = sorted(glob.glob(os.path.join(base, pat))); assert len(f) == 1, (pat, f)
    return json.load(open(f[0]))


def load(e):
    if e['src'] == 'run':
        r = [r for r in one(e['file'])['runs'] if r['Sz'] == e.get('Sz', 1) and r['K'] == e['K'] and e.get('name', '') in r.get('name', '')]
        assert len(r) == 1, (e, len(r))
        return np.array(r[0]['layer_sz']), r[0]['E']
    d = one(e['file']); lev, keep = e.get('level', 0), e.get('keep')
    if keep is None:
        return np.array(d['ritz_layer_sz'][lev]), d['ritz_levels'][lev]
    S, H = (np.array(d[k])[np.ix_(keep, keep)] for k in ('S', 'H')); M = np.array(d['layer_sz_matrix'])[np.ix_(keep, keep)]
    w, U = np.linalg.eigh(S); X = U/np.sqrt(w); ev, V = np.linalg.eigh(X.T @ H @ X); v = X @ V[:, lev]
    return np.einsum('i,ijl,j->l', v, M, v)/(v @ S @ v), ev[lev]


def sizes(n):
    return np.array([2*C if l % 2 == 0 else C for l in range(n)])


rows = []
for e in spec['entries']:
    z, E = load(e); n = len(z); size = sizes(n); N = int(size.sum()); assert N == e['N'], (N, e['N']); m = (n-1)//2
    assert size[m-2:m+3].sum() == 32 and size[:4].sum() == 24
    pk = sorted(np.argsort(z)[-2:].tolist())
    rows.append(dict(e, z=z, E=E, gap=E - e['E_singlet'], n=n, rings=(n+1)//2, c32=z[m-2:m+3].sum(), L=z[:4].sum(), R=z[-4:].sum(), peak=pk,
                     pdist=[min(l, n-1-l) for l in pk], asym=np.abs(z - z[::-1]).max()))

Ns = sorted({r['N'] for r in rows}); STY = {'main': dict(fmt='s-', color='#a50f15', lw=1.2, zorder=3), 'd3200': dict(fmt='o--', color='#08519c', mfc='white', lw=1.0, zorder=4),
                                            'thin': dict(fmt='-', color='0.45', lw=0.7, zorder=2), 'track': dict(fmt='^-', color='#238b45', lw=0.9, ms=3, zorder=3)}
fig, ax = plt.subplots(len(Ns), 2, figsize=(8.6, 1.9*len(Ns) + 0.5), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
seen = {}
for i, N in enumerate(Ns):
    for j, K in enumerate((0, 1)):
        a = ax[i, j]; n = next(r['n'] for r in rows if r['N'] == N); p = (np.arange(n) - (n-1)/2)/2; m = (n-1)//2
        a.axvspan(p[0]-0.25, p[3]+0.25, color='0.9', lw=0, zorder=0); a.axvspan(p[-4]-0.25, p[-1]+0.25, color='0.9', lw=0, zorder=0)
        a.axvspan(p[m-2]-0.25, p[m+2]+0.25, color='#deebf7', lw=0, zorder=0); a.axhline(0, color='0.6', lw=0.5, zorder=1)
        for r in rows:
            if r['N'] == N and r['K'] == K and r['role'] in STY:
                s = dict(STY[r['role']]); fmt = s.pop('fmt'); h, = a.plot(p, r['z']/sizes(n), fmt, **s); seen.setdefault(r['role'], h)
        a.set_ylabel(rf'$\langle S_z\rangle$ per site, $N={N}$, $K={K}$', fontsize=8)
        a.text(-0.17, 1.02, f'({"abcdefghijkl"[2*i+j]})', transform=a.transAxes, fontsize=10)
for a in ax[-1]:
    a.set_xlabel('position from the middle (rings)')
lab = {'main': r'lowest branch, $D=2400$', 'd3200': r'$D=3200$', 'thin': 'single state (pattern A)', 'track': 'from the lengthened 104-spin states'}
fig.legend([seen[k] for k in lab if k in seen], [lab[k] for k in lab if k in seen], loc='outside upper center', ncol=4, fontsize=8)
fig.savefig(out, dpi=200)

fig, a = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True); col = {0: '#2171b5', 1: '#a50f15', 2: '#6a51a3'}; hs = []
for K in sorted({r['K'] for r in rows}):
    for role, kw in (('main', dict(mfc=col[K])), ('d3200', dict(mfc='white'))):
        q = sorted((r for r in rows if r['K'] == K and r['role'] == role and not r.get('provisional')), key=lambda r: r['rings'])
        if q:
            h, = a.plot([r['rings'] for r in q], [r['gap'] for r in q], 'o-' if role == 'main' else 'o', color=col[K], ms=5, lw=0.9, **kw)
            hs.append((h, rf'$K={K}$, $D=' + ('2400$' if role == 'main' else '3200$')))
    q = [r for r in rows if r['K'] == K and r.get('provisional') and r['role'] in ('main', 'd3200')]
    if q:
        h, = a.plot([r['rings'] for r in q], [r['gap'] for r in q], 'x', color=col[K], ms=6); hs.append((h, rf'$K={K}$, not converged'))
a.set_xlabel('rings'); a.set_ylabel(r'$E-E_{\rm singlet}$ ($J$)'); a.set_xticks(sorted({r['rings'] for r in rows}))
fig.legend([h for h, _ in hs], [l for _, l in hs], loc='outside upper center', ncol=2, fontsize=7); fig.savefig(outg, dpi=200)

order = sorted(rows, key=lambda r: (r['N'], r['K'], r['D'], {'main': 0, 'd3200': 0, 'thin': 1, 'track': 1, 'table': 1}[r['role']]))
L = ['| N | K | D | state | in figure | E | gap | central 32 spins (uniform) | ratio | left end region (uniform) | right end region | peak layers (layers from the nearer end) | max L-R |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in order:
    N = r['N']; role = {'main': 'solid', 'd3200': 'dashed', 'thin': 'thin', 'track': 'green', 'table': ''}[r['role']] + (' (not converged)' if r.get('provisional') else '')
    L.append(f'| {N} | {r["K"]} | {r["D"]} | {r.get("note", "")} | {role} | {r["E"]:.7f} | {r["gap"]:.6f} | {r["c32"]:.4f} ({32/N:.3f}) | {r["c32"]*N/32:.2f} | '
             f'{r["L"]:.3f} ({24/N:.3f}) | {r["R"]:.3f} | {r["peak"]} of {r["n"]} ({r["pdist"][0]}, {r["pdist"][1]}) | {r["asym"]:.1e} |')
L += ['', 'Layer profiles, net S_z per layer (layer 0 = left end ring; even layers are rings of 8 spins, odd layers the 4-spin layers between rings):', '']
L += [f'- N={r["N"]} K={r["K"]} D={r["D"]} ({r.get("note", "")}): ' + ' '.join(f'{v:+.4f}' for v in r['z']) for r in order]
open(md, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:len(order)+2])); print('wrote', out, outg, md)
