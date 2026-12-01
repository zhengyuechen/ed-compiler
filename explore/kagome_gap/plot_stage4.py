#!/usr/bin/env python3
"""Kagome gap stage 4: the YC8 lowest triplets K = 1 and K = 0 at every length side by side, with tables.

    plot_stage4.py SPEC.json out.png [out.md]

SPEC.json: {"base": results folder, "entries": [...]}, one entry per (length, momentum) state:
    {"N": 56, "K": 1, "src": "run", "file": "2026-11-23_kagome-gap/yc8_56_D2400_startB_t_4680329.json", "Sz": 1,
     "E_singlet": -24.934802, "note": "..."}
    {"N": 104, "K": 1, "src": "ritz", "file": "2026-11-23_second-state/.../ritz104_K1_mirror.json", "level": 0,
     "keep": null, "E_singlet": -45.954171, "note": "..."}
src = run: a stage-4 / kg_run2 output file, the run with S_z = Sz and K = K (and `name` in its name, if given).
src = ritz: one level of a saved subspace (mirror-symmetric levels; `keep` restricts the subspace to some of its states).
Optional per entry: label, color, style, table_only (true: in the table, not in the figure).  Optional "row_entries": [{"label", "color", "style", "panel": 2 or 3,
"mirror": bool, "t": {file, Sz, K, name}, "s": {file, Sz, K, name}}] -> panels (c), (d): triplet - singlet energy per
bond of every row of bonds (rings, rows ring -> next 4-spin layer, rows 4-spin layer -> next ring) against the row
position; mirror = mean of the triplet and its end-exchanged image (cross terms of the symmetric level left out).
The dotted vertical lines in (a), (b) mark layers 3 and n - 4 (the second 4-spin layer from each end) of each length.

Figure: (a), (b) signed <S_z> per site against the position from the middle of the cylinder (rings), triplet K = 1 and
K = 0.  In a K eigenstate with real tensors every site of a layer has the same <S_z> (translation maps ring site n to
n + 2; the reflection y -> 1/2 - y with complex conjugation maps even to odd ring sites), so the value per site is the
layer total divided by the layer size (2c for a ring, c for the layer between two rings).  (c) net S_z of the four
layers next to each end (mean of the two ends) and of the central half, each divided by its uniform share (spin count of
the window / N), against N.

Table (stdout and out.md): energy, gap to the singlet reference, net S_z of the central three layers, of the central
half, of the central 56 and 64 spins (windows grown symmetrically from the middle layer, as s4lat.window) and of
the four layers next to each end (24 spins, the same end region at every length), each with its uniform share, the
two peak layers with their distance from the nearer end in layers, and the largest left-right difference of the layer
S_z; then the full layer profile of every state."""
import sys, json, os, glob
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})
spec = json.load(open(sys.argv[1])); out = sys.argv[2]; md = sys.argv[3] if len(sys.argv) > 3 else None
base = spec['base']; C = 4


def pick(e):
    """The run of a run file with S_z = Sz, K = K and (optionally) `name` in its name."""
    f = sorted(glob.glob(os.path.join(base, e['file'])))
    assert len(f) == 1, (e['file'], f)
    r = [r for r in json.load(open(f[0]))['runs'] if r['Sz'] == e.get('Sz', 1) and r['K'] == e.get('K', 0) and e.get('name', '') in r.get('name', '')]
    assert len(r) == 1, (e, len(r))
    return r[0]


def load(e):
    if e['src'] == 'run':
        r = pick(e)
        return np.array(r['layer_sz']), r['E']
    f = sorted(glob.glob(os.path.join(base, e['file'])))
    assert len(f) == 1, (e['file'], f)
    d = json.load(open(f[0]))
    lev, keep = e.get('level', 0), e.get('keep')
    if keep is None:
        return np.array(d['ritz_layer_sz'][lev]), d['ritz_levels'][lev]
    S, H = (np.array(d[k])[np.ix_(keep, keep)] for k in ('S', 'H'))
    M = np.array(d['layer_sz_matrix'])[np.ix_(keep, keep)]
    w, U = np.linalg.eigh(S); X = U/np.sqrt(w)
    ev, V = np.linalg.eigh(X.T @ H @ X); v = X @ V[:, lev]
    return np.einsum('i,ijl,j->l', v, M, v)/(v @ S @ v), ev[lev]


def sizes(n):
    return np.array([2*C if l % 2 == 0 else C for l in range(n)])


def window(z, nspins):
    """Net S_z of the window grown symmetrically from the middle layer that holds exactly nspins spins (as
    s4lat.window in dmrg_gpu/v3gs: 104 spins layers 4-12 = 56; 128 spins layers 6-14 = 56, 5-15 = 64); None if no such
    window exists."""
    n = len(z); size = sizes(n); m = (n-1)//2
    for h in range(m+1):
        if size[m-h:m+h+1].sum() == nspins:
            return z[m-h:m+h+1].sum(), (m-h, m+h)
    return None, None


def shares(z):
    n = len(z); size = sizes(n); N = size.sum(); m = (n-1)//2
    best = min((abs(size[m-h:m+h+1].sum() - N/2), h) for h in range(0, m+1, 2))[1]
    w3, wh = slice(m-1, m+2), slice(m-best, m+best+1)
    (w32, l32), (w56, l56), (w64, l64) = window(z, 32), window(z, 56), window(z, 64)
    return dict(c3=z[w3].sum(), u3=size[w3].sum()/N, half=z[wh].sum(), uhalf=size[wh].sum()/N, half_layers=2*best+1,
                w32=w32, l32=l32, w56=w56, l56=l56, w64=w64, l64=l64,
                L=z[:4].sum(), R=z[-4:].sum(), uend=size[:4].sum()/N, peak=sorted(np.argsort(z)[-2:].tolist()), asym=np.abs(z - z[::-1]).max())


rows = []
for e in spec['entries']:
    z, E = load(e); s = shares(z); n = len(z); N = sizes(n).sum(); assert N == e['N'], (N, e['N'])
    rows.append(dict(e, z=z, E=E, gap=E - e['E_singlet'], **s))
def row_diff(re):
    """(triplet - singlet) energy per bond of every row of bonds against its position from the middle (rings).
    mirror: the triplet rows are replaced by the mean of the state and its end-exchanged image (out row of ring j <->
    in row of ring Lx-1-j, ring j <-> ring Lx-1-j); the cross terms of the symmetric combination are left out."""
    t, s = pick(re['t']), pick(re['s']); Lx = max(q['ring'] for q in t['rows']) + 1
    Et = {(q['kind'], q['ring']): q['E'] for q in t['rows']}; Es = {(q['kind'], q['ring']): q['E'] for q in s['rows']}
    img = {'ring': 'ring', 'out': 'in', 'in': 'out'}
    x, y = [], []
    for q in t['rows']:
        k = (q['kind'], q['ring']); e = Et[k]
        if re.get('mirror'):
            e = (e + Et[(img[k[0]], Lx-1-k[1])])/2
        x.append(q['x']/2 - (Lx-1)/2); y.append((e - Es[k])/(2*C))
    return np.array(x), np.array(y)


Ns = sorted({r['N'] for r in rows}); cmap = plt.get_cmap('Reds'); col = {N: cmap(0.4 + 0.55*i/max(1, len(Ns)-1)) for i, N in enumerate(Ns)}
npan = 2 + max([re.get('panel', 2) - 1 for re in spec.get('row_entries', [])] + [1])
fig, ax = plt.subplots(1, npan, figsize=(4.2*npan, 3.5), constrained_layout=True)
for a, K in ((ax[0], 1), (ax[1], 0)):
    for r in sorted((r for r in rows if r['K'] == K and not r.get('table_only')), key=lambda r: r['N']):
        n = len(r['z']); p = (np.arange(n) - (n-1)/2)/2
        a.plot(p, r['z']/sizes(n), r.get('style', 's-'), color=r.get('color', col[r['N']]), label=r.get('label', f'{r["N"]} spins'))
        for l in (3, n-4):                                             # second 4-spin layer from each end
            a.axvline(p[l], color=r.get('color', col[r['N']]), lw=0.6, ls=':', zorder=0)
    a.axhline(0, color='0.75', lw=0.6, zorder=0); a.set_xlabel('position from the middle (rings)')
    a.set_ylabel(rf'$\langle S_z\rangle$ per site, YC8 triplet $K={K}$'); a.legend(fontsize=6.5, loc='upper center', ncol=2)
    lo, hi = a.get_ylim(); a.set_ylim(lo, hi + 0.35*(hi - lo))
for re in spec.get('row_entries', []):
    x, y = row_diff(re); ax[re.get('panel', 2)].plot(x, y, re.get('style', 'o-'), color=re['color'], label=re['label'], ms=2.5, lw=0.9)
for a in ax[2:]:
    a.axhline(0, color='0.75', lw=0.6, zorder=0); a.set_xlabel('row position from the middle (rings)')
    a.set_ylabel(r'triplet $-$ singlet, energy per bond of a row ($J$)'); a.legend(fontsize=6.5, ncol=2, loc='upper center')
    lo, hi = a.get_ylim(); a.set_ylim(lo, hi + 0.3*(hi - lo))
for a, l in zip(ax, 'abcdef'):
    a.text(-0.2, 1.03, f'({l})', transform=a.transAxes, fontsize=10)
fig.savefig(out, dpi=200)
def wcell(v, lay, nspins, N):
    return '' if v is None else f'{v:.4f} ({nspins/N:.3f}; layers {lay[0]}-{lay[1]})'


order = sorted(rows, key=lambda r: (r['K'] == 0, r['N']))
head = ('| N | K | state | E | gap | central 3 (unif) | central half (unif) | central 32 spins (unif) | central 56 spins (unif) | central 64 spins (unif) | 4 end layers L / R (unif) | peak layers (layers from the nearer end) | max L-R |\n'
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|')
lines = [head] + [f'| {r["N"]} | {r["K"]} | {r.get("note", "")} | {r["E"]:.8f} | {r["gap"]:.6f} | {r["c3"]:.3f} ({r["u3"]:.3f}) | {r["half"]:.3f} ({r["uhalf"]:.3f}, {r["half_layers"]} layers) | '
                  f'{wcell(r["w32"], r["l32"], 32, r["N"])} | {wcell(r["w56"], r["l56"], 56, r["N"])} | {wcell(r["w64"], r["l64"], 64, r["N"])} | '
                  f'{r["L"]:.3f} / {r["R"]:.3f} ({r["uend"]:.3f}) | {r["peak"]} of {len(r["z"])} ({", ".join(str(min(l, len(r["z"])-1-l)) for l in r["peak"])}) | {r["asym"]:.1e} |' for r in order]
lines += ['', 'Full layer profile, net S_z per layer (layer 0 = left end ring; even layers are rings of 8 spins, odd layers the 4-spin layers between rings):', '']
lines += [f'- N={r["N"]} K={r["K"]} ({r.get("note", "")}): ' + ' '.join(f'{v:+.4f}' for v in r['z']) for r in order]
print('\n'.join(lines)); print('wrote', out)
if md:
    open(md, 'w').write('\n'.join(lines) + '\n')
