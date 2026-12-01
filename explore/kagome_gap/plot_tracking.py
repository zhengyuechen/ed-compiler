#!/usr/bin/env python3
"""Kagome gap stage 4.4: tracking a state across a lengthening (104 B -> 128, 128 F -> 152).

    plot_tracking.py SPEC.json out.png out.md

SPEC: {"base": folder, "panels": [{"key": "c", "caption": "...", "start": file of lengthen.py (its layer_sz is the state
right after the lengthening: source layers unchanged, new layers zero), "E_singlet": reference of the long cylinder,
"curves": [{"file": run file (s4_orth.py / stage4.py output), "flip": bool, "role": "direct" | "mirror" | "mid",
"sweep": optional sweep number (default: the final state), "note": "..."}]}]}

Every panel is drawn in the frame of its start state (layer 0 = left end of the long cylinder).  flip = the run was
started from the exact mirror image of that start; its profile is reversed so that both runs are read in one
orientation.  Drawn: signed <S_z> per site (layer total / layer size) against the layer index; grey band = the new
layers (its inner edge is the old end, the axis edge the new end); dotted lines = the two layers with the largest S_z of
the source; black open circles = the state right after the lengthening (= the source on its own layers); red = free
continuation of this start, blue dashed = free continuation of the mirror-image start (reversed), thin orange = an
intermediate sweep.

out.md per curve, in the same frame: energy, gap, sweeps and the last change of E, net S_z of the two fixed end regions
(4 layers = 24 spins each) and of the central half (the odd number of layers around the middle layer whose spin count is
nearest N/2), the two largest layers with their distance to the nearer end, and for the half of the cylinder that
holds the lump moved away from its end ("near" = the side of the new layers): its net S_z and the centre of mass of
its positive S_z in layers from the new end; net S_z of the other half."""
import sys, json, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'legend.frameon': False})
spec = json.load(open(sys.argv[1])); out, md = sys.argv[2], sys.argv[3]; base = spec['base']


def first_json(path):
    t = open(os.path.join(base, path)).read(); return json.JSONDecoder().raw_decode(t)[0]


def sizes(n):
    return np.array([8 if l % 2 == 0 else 4 for l in range(n)])


def measures(z, near_left):
    n = len(z); s = sizes(n); N = s.sum(); m = (n - 1)//2; h = min(range(0, m + 1), key=lambda h: abs(s[m-h:m+h+1].sum() - N/2)); pk = np.argsort(z)[-2:][::-1]
    zz = z if near_left else z[::-1]; near = zz[:m]; pos = np.clip(near, 0, None); com = float((np.arange(m)*pos).sum()/pos.sum()) if pos.sum() > 0 else float('nan')
    return dict(L=z[:4].sum(), R=z[-4:].sum(), half=z[m-h:m+h+1].sum(), half_layers=(m-h, m+h), half_spins=int(s[m-h:m+h+1].sum()), peaks=[(int(p), int(min(p, n-1-p)), float(z[p])) for p in pk],
                near=float(near.sum()), com=com, far=float(zz[m+1:].sum()), mid=float(zz[m]))


STY = {'direct': dict(color='#a50f15', ls='-', marker='s', lw=1.2, zorder=4), 'mirror': dict(color='#08519c', ls='--', marker='o', mfc='white', lw=1.0, zorder=3),
       'mid': dict(color='#238b45', ls='-', marker='^', lw=1.0, zorder=3), 'step': dict(color='#d95f0e', ls='-', lw=0.7, zorder=2)}
P = spec['panels']; fig, ax = plt.subplots(len(P), 1, figsize=(7.4, 1.75*len(P) + 0.6), constrained_layout=True, squeeze=False); seen = {}
L = ['| panel | state | E | gap | sweeps | last change of E | left end region | right end region | central half (layers, spins) | two largest layers: layer (from nearer end) S_z | near half: S_z | near half: centre of mass from the new end | other half: S_z |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for i, p in enumerate(P):
    a = ax[i, 0]; st = first_json(p['start']); z0 = np.array(st['layer_sz']); n = len(z0); new = st['inserted_layers']; near_left = new[0] < n//2; x = np.arange(n)
    a.axvspan(new[0] - 0.5, new[-1] + 0.5, color='0.88', lw=0, zorder=0); a.axhline(0, color='0.6', lw=0.5, zorder=1)
    for pk in np.argsort(z0)[-2:]:
        a.axvline(pk, color='0.3', lw=0.7, ls=':', zorder=1)
    h, = a.plot(x, z0/sizes(n), 'o', color='k', mfc='white', ms=3.5, zorder=5); seen.setdefault('start', h); a.plot(x, z0/sizes(n), '-', color='k', lw=0.6, zorder=2)
    m0 = measures(z0, near_left); ES = p['E_singlet']

    def line(name, E, nsw, dE, mm):
        g = '' if E is None else f'{E - ES:.6f}'; e = '' if E is None else f'{E:.7f}'
        L.append(f'| ({p["key"]}) | {name} | {e} | {g} | {nsw} | {dE} | {mm["L"]:.3f} | {mm["R"]:.3f} | {mm["half"]:.3f} ({mm["half_layers"][0]}-{mm["half_layers"][1]}, {mm["half_spins"]}) | ' +
                 ', '.join(f'{q[0]} ({q[1]}) {q[2]:.3f}' for q in mm['peaks']) + f' | {mm["near"]:.3f} | {mm["com"]:.2f} | {mm["far"]:.3f} |')
    line('right after the lengthening (E of the product with the new layers)', st.get('energy'), '', '', m0)
    for c in p.get('curves', []):
        f = os.path.join(base, c['file'])
        if not os.path.exists(f):
            L.append(f'| ({p["key"]}) | {c.get("note", c["file"])} | not finished | | | | | | | | | | |'); continue
        r = json.load(open(f))['runs'][0]; sw = r['sweeps']
        if 'sweep' in c:
            s = sw[c['sweep'] - 1]; z = np.array(s['layer_sz']); E = s['E']; nsw = f'sweep {c["sweep"]} of {len(sw)}'; dE = f'{sw[c["sweep"]-1]["E"] - sw[c["sweep"]-2]["E"]:+.1e}' if c['sweep'] > 1 else ''
        else:
            z = np.array(r['layer_sz']); E = r['E']; nsw = str(len(sw)) + (f' (+{c["before"]} before)' if 'before' in c else ''); dE = f'{sw[-1]["E"] - sw[-2]["E"]:+.1e}'
        if c.get('flip'):
            z = z[::-1]
        role = 'step' if 'sweep' in c else c['role']; s_ = dict(STY[role]); h, = a.plot(x, z/sizes(n), **s_); seen.setdefault(role, h); line(c.get('note', c['file']), E, nsw, dE, measures(z, near_left))
    a.set_ylabel(r'$\langle S_z\rangle$ per site', fontsize=8); a.text(-0.085, 1.0, f'({p["key"]})', transform=a.transAxes, fontsize=10); a.set_xlim(-0.7, max(len(json.JSONDecoder().raw_decode(open(os.path.join(base, q['start'])).read())[0]['layer_sz']) for q in P) - 0.3)
ax[-1, 0].set_xlabel('layer (0 = left end ring; even layers are rings, odd layers the 4-spin layers)')
lab = {'start': 'right after the lengthening', 'direct': 'free continuation', 'mirror': 'free continuation of the mirror-image start (reversed)', 'mid': 'rings inserted in the middle', 'step': 'intermediate sweep'}
fig.legend([seen[k] for k in lab if k in seen], [lab[k] for k in lab if k in seen], loc='outside upper center', ncol=3, fontsize=7.5)
fig.savefig(out, dpi=200); open(md, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('wrote', out, md)
