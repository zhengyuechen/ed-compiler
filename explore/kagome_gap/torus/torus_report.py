#!/usr/bin/env python3
"""Kagome gap stage 6 (periodic tori): tables and figure of the block2 SU(2) runs against the exact energies.

    torus_report.py RESULTS_DIR      (reads published.json, b2/NAME.json; writes calibration.md, sizes.md, gap_vs_size.png)

Per torus with exact energies (36d, 48) and per M (SU(2) multiplets): E0 (S = 0), E1 (S = 1), their differences from the
reference values (positive = above; both are variational), E1 - E0 and its difference from the reference, which is the
difference of the two.  36d: both references are exact.  48: E0 is exact; the S = 1 reference is the published M-point
candidate (odd-spin sectors at Sigma and Lambda were not computed in the published ED), not an exact gap.  An energy at a given M is the lowest energy of the sweeps without noise at that M; "last" = the change of the energy
in the last sweep at that M (the run is still moving when it is not small against the error).  A gap needs both sectors at
the same M.  For 48 sites also E1(DMRG) - E0(exact) and the distance of E1 from the published sector energies."""
import sys, os, json
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'lines.linewidth': 1.1, 'lines.markersize': 4, 'legend.frameon': False})
R = sys.argv[1]; pub = json.load(open(os.path.join(R, 'published.json')))
EX = {'36d': dict(E0=-15.781555118, gap=0.164189901, runs=('p6-36d-S0', 'p6-36d-S1'), label='36 sites (4,-2),(-2,4)', ref1='exact', refg='exact'),
      '48': dict(E0=-21.057787063, gap=0.168217, E1=-20.889569935, runs=('p6-48r-S0', 'p6-48r-S1'), label='48 sites (4,0),(0,4)', EM=-20.889569935, EG=-20.882732807,
                ref1='published M-point candidate', refg='published candidate (Gamma and M sectors only; Sigma and Lambda not computed)')}
for v in EX.values(): v.setdefault('E1', v['E0'] + v['gap'])


def levels(name):
    f = os.path.join(R, 'b2', name + '.json')
    if not os.path.exists(f): return {}
    d = json.load(open(f)); out = {}
    for M in sorted({s['M'] for s in d['sweeps']}):
        own = [s for s in d['sweeps'] if s['M'] == M]; quiet = [s for s in own if s['noise'] == 0]; use = quiet or own
        last = use[-1]['E'] - use[-2]['E'] if len(use) > 1 else float('nan')
        status = 'warm-up (noise on)' if not quiet else ('still falling' if not abs(last) < TOL else 'settled')
        out[M] = dict(E=min(s['E'] for s in use), last=last, n=len(own), dw=use[-1]['discarded'], sec=use[-1]['seconds_per_sweep'], status=status)
    return out


TOL = 1e-4                                                            # a row is "settled" when the last sweep at its M moved the energy by less than this
L = ['Energies in units of J.  M = SU(2) multiplets kept.  Status of a row: "settled" = the last sweep at this M changed the energy by less than 1e-4; "still falling" = by more (an intermediate value, the run was moved on or is still at this M); "warm-up" = sweeps with noise only (intermediate).', '']; data = {}
for key, x in EX.items():
    s0, s1 = levels(x['runs'][0]), levels(x['runs'][1]); data[key] = (s0, s1); c = lambda v, f: '' if v is None else f.format(v)
    L += [f'### {x["label"]}: exact E0 = {x["E0"]:.9f}; lowest S = 1, {x["ref1"]}: {x["E1"]:.9f}; E1 - E0, {x["refg"]}: {x["gap"]:.9f}', '',
          f'| M | E0 (S=0) | E0 − exact | last change, sweeps, status | E1 (S=1) | E1 − {x["ref1"]} | last change, sweeps, status | E1 − E0 (both DMRG) | minus the {x["ref1"] if key == "48" else "exact"} gap | this difference / larger of the two energy differences |', '|---|---|---|---|---|---|---|---|---|---|']
    for M in sorted(set(s0) | set(s1)):
        a, b = s0.get(M), s1.get(M); e0 = a['E'] - x['E0'] if a else None; e1 = b['E'] - x['E1'] if b else None; g = b['E'] - a['E'] if a and b else None
        st = lambda u: '' if u is None else f'{u["last"]:+.1e}, {u["n"]}, {u["status"]}'
        L.append(f'| {M} | {c(a and a["E"], "{:.7f}")} | {c(e0, "{:+.5f}")} | {st(a)} | {c(b and b["E"], "{:.7f}")} | {c(e1, "{:+.5f}")} | {st(b)} | {c(g, "{:.5f}")} | {c(g - x["gap"] if g is not None else None, "{:+.5f}")} | {c(abs(e1 - e0)/max(e0, e1) if g is not None else None, "{:.2f}")} |')
    L.append('')
    if key == '48':
        L += ['| M | E1 (S=1) | status | E1(DMRG) − E0(DMRG) | E1(DMRG) − E0(exact) | E1 − published M-point level (−20.889569935) | E1 − published Gamma level (−20.882732807) | change of E1 from the previous M |', '|---|---|---|---|---|---|---|---|']; prev = None
        for M in sorted(s1):
            b = s1[M]; a = s0.get(M); ch = '' if prev is None else f'{b["E"] - prev:+.5f}'
            L.append(f'| {M} | {b["E"]:.7f} | {b["status"]} | {c(b["E"] - a["E"] if a else None, "{:.5f}")} | {b["E"] - x["E0"]:.5f} | {b["E"] - x["EM"]:+.5f} | {b["E"] - x["EG"]:+.5f} | {ch} |'); prev = b['E']
        L.append('')
    L += ['| M | seconds per sweep, S=0 | S=1 | largest discarded weight of the last sweep, S=0 | S=1 |', '|---|---|---|---|---|']
    for M in sorted(set(s0) | set(s1)):
        a, b = s0.get(M), s1.get(M); L.append(f'| {M} | {c(a and a["sec"], "{:.0f}")} | {c(b and b["sec"], "{:.0f}")} | {c(a and a["dw"], "{:.1e}")} | {c(b and b["dw"], "{:.1e}")} |')
    L.append('')
open(os.path.join(R, 'calibration.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# ---------------------------------------------------------------- the two tables of REPORT.md (between the markers <!-- T36 --> and <!-- T48 -->)
def zh(u):
    if u is None: return ''
    return {'settled': f'settled ({u["n"]} sweeps, last {u["last"]:+.0e})', 'still falling': f'**intermediate** ({u["n"]} sweeps, last {u["last"]:+.0e})', 'warm-up (noise on)': f'**intermediate** (warm-up, {u["n"]} sweeps with noise)'}[u['status']]
f_ = lambda v, s: '' if v is None else s.format(v)
x = EX['36d']; s0, s1 = data['36d']; T36 = ['| $M$ | $E_0$ | $E_0-E_0^{\\rm ED}$ | status | $E_1$ | $E_1-E_1^{\\rm ED}$ | status | $E_1-E_0$ | minus the exact gap |', '|---|---|---|---|---|---|---|---|---|']
for M in sorted(set(s0) | set(s1)):
    if M < 500: continue
    a, b = s0.get(M), s1.get(M); g = b['E'] - a['E'] if a and b else None
    T36.append(f'| {M} | {f_(a and a["E"], "{:.5f}")} | {f_(a and a["E"] - x["E0"], "{:+.5f}")} | {zh(a)} | {f_(b and b["E"], "{:.5f}")} | {f_(b and b["E"] - x["E1"], "{:+.5f}")} | {zh(b)} | {f_(g, "{:.5f}")} | {f_(g - x["gap"] if g is not None else None, "{:+.5f}")} |')
x = EX['48']; s0, s1 = data['48']; prev = None
T48 = ['| $M$ | status ($S=0$; $S=1$) | $E_0$ | $E_0-E_0^{\\rm ED}$ | $E_1$ | $E_1$ minus the published M-point candidate | change of $E_1$ from the previous $M$ | $E_1^{\\rm DMRG}-E_0^{\\rm DMRG}$ | that minus the candidate gap 0.168217 | $E_1^{\\rm DMRG}-E_0^{\\rm ED}$ |', '|---|---|---|---|---|---|---|---|---|---|']
for M in sorted(set(s0) | set(s1)):
    a, b = s0.get(M), s1.get(M); g = b['E'] - a['E'] if a and b else None
    T48.append(f'| {M} | {zh(a)}; {zh(b)} | {f_(a and a["E"], "{:.5f}")} | {f_(a and a["E"] - x["E0"], "{:+.5f}")} | {f_(b and b["E"], "{:.5f}")} | {f_(b and b["E"] - x["EM"], "{:+.5f}")} | {f_(b["E"] - prev if b and prev is not None else None, "{:+.5f}")} | {f_(g, "{:.5f}")} | {f_(g - x["gap"] if g is not None else None, "{:+.5f}")} | {f_(b and b["E"] - x["E0"], "{:.5f}")} |')
    if b: prev = b['E']
rp = os.path.join(R, 'REPORT.md')
if os.path.exists(rp):
    import re
    txt = open(rp).read()
    for tag, rows in (('T36', T36), ('T48', T48)):
        txt, n = re.subn(f'<!-- {tag} -->.*?<!-- /{tag} -->', lambda m: f'<!-- {tag} -->\n' + '\n'.join(rows) + f'\n<!-- /{tag} -->', txt, flags=re.S); print('REPORT.md table', tag, 'replaced' if n else 'marker not found')
    open(rp, 'w').write(txt)

# ---------------------------------------------------------------- figure: (a) gap against 1/l, (b) errors against 1/M
fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.4), constrained_layout=True); H = {}
ell = lambda N: np.sqrt(N/3)
ed_h = [(r['N'], r['gap']) for r in pub['rows'] if r['method'] == 'ED' and r['hex']]; ed_o = [(r['N'], r['gap']) for r in pub['rows'] if r['method'] == 'ED' and not r['hex']]
H['exact diagonalisation, other tori (published)'], = ax[0].plot([1/ell(n) for n, _ in ed_o], [g for _, g in ed_o], 'o', color='0.7', ms=3, zorder=1)
H['exact diagonalisation, symmetric tori (published; 48 sites: candidate from the Gamma and M sectors only)'], = ax[0].plot([1/ell(n) for n, _ in ed_h], [g for _, g in ed_h], 'o', color='k', zorder=5)
for meth, mk, col, lab in (('DMRG SU(2)', 's', '#08519c', 'DMRG, Depenbrock et al. 2012'), ('DMRG', 'D', '#6baed6', 'DMRG, Jiang et al. 2008'), ('neural', '^', '#238b45', 'neural network, Duric et al. 2025')):
    pts = [(r['N'], r['gap']) for r in pub['rows'] if r['method'].startswith(meth) and (meth != 'DMRG' or not r['method'].startswith('DMRG SU')) and 'gap' in r]
    if pts: H[lab], = ax[0].plot([1/ell(n) for n, _ in pts], [g for _, g in pts], mk, color=col, mfc='white', zorder=4)
cm = plt.cm.autumn_r
for key, x in EX.items():
    s0, s1 = ({M: u for M, u in s.items() if u['status'] != 'warm-up (noise on)'} for s in data[key]); data[key] = (s0, s1); Ms = sorted(set(s0) & set(s1)); N = int(x['label'].split()[0])
    for k, M in enumerate(Ms):
        h, = ax[0].plot([1/ell(N)], [s1[M]['E'] - s0[M]['E']], 'x', color=cm(0.3 + 0.7*k/max(1, len(Ms) - 1)), ms=5, zorder=6)
    if Ms: H['this work, block2 SU(2), increasing M (light to dark)'] = h
g48 = EX['48']['gap']; xs = np.linspace(0, 0.52, 50)
H['proportional to 1/l through the published 48-site candidate'], = ax[0].plot(xs, g48*4*xs, ':', color='0.4', lw=0.8, zorder=0); H['constant at the published 48-site candidate'], = ax[0].plot(xs, 0*xs + g48, '--', color='0.4', lw=0.8, zorder=0)
ax[0].set_xlim(0, 0.52); ax[0].set_ylim(0, 0.45); ax[0].set_xlabel(r'$1/\ell$, $\ell=\sqrt{N/3}$'); ax[0].set_ylabel(r'$E(S{=}1)-E(S{=}0)$')
sty = {'36d': 'o', '48': 's'}
for key, x in EX.items():
    s0, s1 = data[key]
    for s, E, col, nm in ((s0, x['E0'], '#08519c', 'S = 0'), (s1, x['E1'], '#a50f15', 'S = 1')):
        Ms = sorted(s)
        if Ms: H[f'{x["label"].split(" (")[0]}: E({nm}) minus ' + ('exact' if nm == 'S = 0' or key == '36d' else 'published M-point candidate')], = ax[1].plot([1/M for M in Ms], [s[M]['E'] - E for M in Ms], '-' + sty[key], color=col, mfc='white' if key == '48' else col)
    Ms = sorted(set(s0) & set(s1))
    if Ms: H[f'{x["label"].split(" (")[0]}: E1 - E0 (both DMRG) minus ' + ('exact gap' if key == '36d' else 'published candidate gap')], = ax[1].plot([1/M for M in Ms], [s1[M]['E'] - s0[M]['E'] - x['gap'] for M in Ms], '--' + sty[key], color='k', mfc='white' if key == '48' else 'k')
ax[1].axhline(0, color='0.6', lw=0.5); ax[1].set_xlabel('1/M (SU(2) multiplets kept)'); ax[1].set_ylabel('energy minus reference value'); ax[1].set_xlim(0, None)
for a, s in zip(ax, 'ab'): a.text(-0.16, 1.02, f'({s})', transform=a.transAxes, fontsize=10)
short = {'exact diagonalisation, other tori (published)': '(a) ED, other tori (published)',
         'exact diagonalisation, symmetric tori (published; 48 sites: candidate from the Gamma and M sectors only)': '(a) ED, symmetric tori (published; 48: Gamma, M only)',
         'DMRG, Depenbrock et al. 2012': '(a) DMRG, Depenbrock 2012', 'DMRG, Jiang et al. 2008': '(a) DMRG, Jiang 2008', 'neural network, Duric et al. 2025': '(a) neural network, Duric 2025',
         'this work, block2 SU(2), increasing M (light to dark)': '(a) block2 SU(2), this work (M: light to dark)',
         'proportional to 1/l through the published 48-site candidate': '(a) proportional to 1/l through the 48-site candidate',
         'constant at the published 48-site candidate': '(a) constant at the 48-site candidate'}
lab = [short.get(k, '(b) ' + k.replace(' sites:', ':').replace('published M-point candidate', 'M candidate').replace('published candidate gap', 'candidate gap')) for k in H]
fig.legend(list(H.values()), lab, loc='outside lower center', ncol=2, fontsize=6.0)
fig.savefig(os.path.join(R, 'gap_vs_size.png'), dpi=200); print('wrote', os.path.join(R, 'gap_vs_size.png'))
