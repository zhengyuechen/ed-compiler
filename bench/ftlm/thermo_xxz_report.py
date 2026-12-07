#!/usr/bin/env python3
"""Thermodynamics of an XXZ cluster in a field along z from thermo_run.py output (all S_z sectors, one parameter point).

  H = J sum_<ij> [S^z S^z + alpha (S^x S^x + S^y S^y)] - h sum S^z,   units: J = J_z = 1, k_B = 1, g mu_B = 1.

Outputs (in OUTDIR, file stem STEM):
  STEM.json   T = 0 magnetisation curve (lowest level per M -> M(h) staircase, plateaus), C/N, S/N, m, chi on a (T, h) grid
              with the even/odd-chain half difference, isentropes T(h) at fixed S/N;
  STEM_C.png, STEM_M.png, STEM_S.png   figures without titles (captions go in the report).
Usage: thermo_xxz_report.py OUTDIR STEM file.jsonl [...] [--hmax H] [--fix]"""
import sys, os, json, math, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thermo_post as TP

ap = argparse.ArgumentParser()
ap.add_argument('outdir'); ap.add_argument('stem'); ap.add_argument('files', nargs='+')
ap.add_argument('--hmax', type=float, default=0.0, help='largest field (default: 1.1 x saturation)')
ap.add_argument('--fix', action='store_true'); ap.add_argument('--no-plots', action='store_true')
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
d = TP.load(args.files, fix=args.fix)
N = d.N
summ = d.summary()
alpha = next(iter(d.recs.values())).get('alpha', 1.0)

# ---------------------------------------------------------------- T = 0 magnetisation curve
Emin = {float(M): E for M, E in summ['E_min_by_M'].items()}
Ms = sorted(Emin)                                   # M >= 0 (the mirror sectors have the same lowest level)
steps = []                                          # field at which M -> next M on the lower convex hull
cur = Ms[0]; h = 0.0
while cur != Ms[-1]:
    best = min(((Emin[m]-Emin[cur])/(m-cur), m) for m in Ms if m > cur)
    steps.append(dict(h=best[0], M_from=cur, M_to=best[1])); cur = best[1]
hsat = steps[-1]['h']
plateaus = []                                       # field ranges with constant M (widths), M/(N/2)
prev = 0.0
for s in steps:
    plateaus.append(dict(m=s['M_from']/(N/2), M=s['M_from'], h_lo=prev, h_hi=s['h'], width=s['h']-prev)); prev = s['h']
plateaus.append(dict(m=1.0, M=N/2, h_lo=hsat, h_hi=None, width=None))

# ---------------------------------------------------------------- (T, h) grid
class Fast:
    """The same quantities as thermo_post.Data.thermo, through per-M sums on the T grid: a field only reweights sectors,
    Z(T, h) = sum_M exp(-(E_M - h M - E0(h))/T) z_M(T) with z_M = sum_levels w exp(-(E - E_M)/T), E_M the lowest level of M."""
    def __init__(self, which, T):
        Ms, Es, Ws = d.flat(which); self.T = T
        self.M = np.unique(Ms); self.EM = np.array([Es[Ms == m].min() for m in self.M])
        self.z = np.zeros((len(self.M), len(T))); self.e1 = np.zeros_like(self.z); self.e2 = np.zeros_like(self.z)
        for i, m in enumerate(self.M):
            sel = Ms == m; E = Es[sel]-self.EM[i]; w = Ws[sel]
            for c in range(0, len(E), 20000):
                B = w[c:c+20000, None]*np.exp(-E[c:c+20000, None]/T[None, :])
                self.z[i] += B.sum(0); self.e1[i] += (B*E[c:c+20000, None]).sum(0); self.e2[i] += (B*E[c:c+20000, None]**2).sum(0)
        self.e1 /= self.z; self.e2 /= self.z                               # moments of E - E_M inside sector M

    def thermo(self, h):
        T = self.T; M = self.M[:, None]; base = self.EM[:, None]-h*M      # lowest level of each sector in the field
        E0 = base.min(); lw = np.log(np.maximum(self.z, 1e-300))-(base-E0)/T[None, :]
        lmax = lw.max(0); p = np.exp(lw-lmax[None, :]); Z = p.sum(0); p /= Z
        x1 = base-E0+self.e1; x2 = (base-E0)**2+2*(base-E0)*self.e1+self.e2        # moments of E_h - E0
        e1 = (p*x1).sum(0); e2 = (p*x2).sum(0); m1 = (p*M).sum(0); m2 = (p*M*M).sum(0)
        return dict(E=(e1+E0)/N, C=(e2-e1*e1)/T**2/N, S=(np.log(Z)+lmax+e1/T)/N, chi=(m2-m1*m1)/T/N, m=m1/(N/2))


T = np.geomspace(0.01, 10, 241)
hmax = args.hmax or 1.1*hsat
H = np.linspace(0, hmax, 89)
F = {w: Fast(w, T) for w in ('all', 0, 1)}
chk_full, _ = d.thermo(T[::40], 0.37*hsat)                                  # spot check against thermo_post
chk_fast = F['all'].thermo(0.37*hsat)
assert all(np.abs(chk_full[k]-chk_fast[k][::40]).max() <= 1e-8*np.abs(chk_full[k]).max()+1e-12 for k in chk_full), 'fast thermo differs from thermo_post'
grid = {k: np.zeros((len(H), len(T))) for k in ('C', 'S', 'm', 'chi', 'E')}
half = {k: np.zeros((len(H), len(T))) for k in ('C', 'S', 'm', 'chi')}
for i, h in enumerate(H):
    full = F['all'].thermo(h); a = F[0].thermo(h); b = F[1].thermo(h)
    for k in grid:
        grid[k][i] = full[k]
    for k in half:
        half[k][i] = 0.5*np.abs(a[k]-b[k])

# isentropes: T(h) at fixed S/N (S grows monotonically with T at fixed h)
Svals = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
isent = {}
for s0 in Svals:
    row = []
    for i in range(len(H)):
        S = grid['S'][i]
        if S[0] <= s0 <= S[-1]:
            row.append(float(np.exp(np.interp(s0, S, np.log(T)))))
        else:
            row.append(None)
    isent[str(s0)] = row

out = dict(N=N, alpha=alpha, J=d.J, blocks=summ['blocks'], lanczos_blocks=summ['lanczos_blocks'], dense_blocks=summ['dense_blocks'],
           ln_weight_minus_ln2=summ['ln_total_weight_per_site']-math.log(2), fixed_levels=d.fixed_levels,
           E_min_by_M=Emin, magnetisation_steps=steps, plateaus=plateaus, h_sat=hsat,
           T=T.tolist(), h=H.tolist(), **{k: v.tolist() for k, v in grid.items()},
           **{k+'_half_diff': v.tolist() for k, v in half.items()}, isentropes=isent)
json.dump(out, open(os.path.join(args.outdir, args.stem+'.json'), 'w'))
third = [p for p in plateaus if abs(p['m']-1/3) < 1e-9]
print(f"N {N} alpha {alpha}: h_sat {hsat:.6f}; 1/3 plateau {third[0]['h_lo']:.4f}..{third[0]['h_hi']:.4f}" if third else
      f"N {N} alpha {alpha}: h_sat {hsat:.6f}; no 1/3 plateau on this cluster")
print(f"ln W/N - ln 2 = {out['ln_weight_minus_ln2']:.2e}; fixed levels {d.fixed_levels}")

if not args.no_plots:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0})
    # C/N vs T at a few fields
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for frac, c in zip((0, 0.2, 0.4, 0.6, 0.8, 1.0), plt.cm.viridis(np.linspace(0, 0.9, 6))):
        i = int(round(frac*hsat/hmax*(len(H)-1)))
        ax.plot(T, grid['C'][i], color=c, label=f'{H[i]:.2f}')
        ax.fill_between(T, grid['C'][i]-half['C'][i], grid['C'][i]+half['C'][i], color=c, alpha=0.2, lw=0)
    ax.set_xscale('log'); ax.set_xlabel('$T/J_z$'); ax.set_ylabel('$C/N$'); ax.legend(title='$h/J_z$', fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, args.stem+'_C.png'), dpi=200); plt.close(fig)
    # m(h): T = 0 staircase and finite T
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    hs_ = [0.0]; ms_ = [0.0]
    for s in steps:
        hs_ += [s['h'], s['h']]; ms_ += [s['M_from']/(N/2), s['M_to']/(N/2)]
    hs_.append(hmax); ms_.append(1.0)
    ax.plot(hs_, ms_, color='k', label='0')
    for t, c in zip((0.05, 0.1, 0.2), plt.cm.plasma(np.linspace(0.1, 0.7, 3))):
        j = int(np.argmin(np.abs(T-t)))
        ax.plot(H, grid['m'][:, j], color=c, label=f'{T[j]:.2f}')
    ax.axhline(1/3, color='0.7', lw=0.5, ls=':')
    ax.set_xlabel('$h/J_z$'); ax.set_ylabel('$m = M/M_{sat}$'); ax.legend(title='$T/J_z$', fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, args.stem+'_M.png'), dpi=200); plt.close(fig)
    # S(T, h) map with isentropes
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    pc = ax.pcolormesh(H, T, grid['S'].T, shading='auto', cmap='magma', vmin=0, vmax=math.log(2))
    for s0 in Svals:
        y = np.array([v if v is not None else np.nan for v in isent[str(s0)]])
        ax.plot(H, y, color='w', lw=0.6)
    ax.set_yscale('log'); ax.set_ylim(0.01, 3); ax.set_xlabel('$h/J_z$'); ax.set_ylabel('$T/J_z$')
    fig.colorbar(pc, ax=ax, label='$S/N$'); fig.tight_layout(); fig.savefig(os.path.join(args.outdir, args.stem+'_S.png'), dpi=200)
    plt.close(fig)
