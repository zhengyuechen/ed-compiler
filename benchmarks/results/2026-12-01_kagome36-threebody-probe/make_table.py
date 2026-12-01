#!/usr/bin/env python3
"""Tables of README.md from three36_G.json (bench/probe_run.py output): poles of every probe from its Lanczos
coefficients after 300 and 400 steps, absolute weights (share x total), and the irrep of each low level of the
unprojected three-spin probe (matched by energy to the projected runs).

    python3 make_table.py [three36_G.json]"""
import sys, json
import numpy as np
from scipy.linalg import eigh_tridiagonal

TARGET = 0.174680855          # Gamma level reached by the A2 chirality probe (2026-11-23 record)
f = sys.argv[1] if len(sys.argv) > 1 else 'three36_G.json'
R = json.load(open(f))
E0 = R['E0']


def poles(p, m):
    a, b = np.array(p['alphas'][:m]), np.array(p['betas'][:m])
    th, U = eigh_tridiagonal(a, b[:len(a)-1])
    out = []
    for x, w in zip(th-E0, U[0]**2):
        if out and abs(x-out[-1][0]) < 1e-7:
            out[-1][1] += float(w)
        else:
            out.append([float(x), float(w)])
    return out


def at(pl, e, tol=1e-6):
    hit = [w for x, w in pl if abs(x-e) < tol]
    return sum(hit) if hit else 0.0


P = {p['probe']: p for p in R['probes']}
print(f"E0 = {E0:.10f}, residual {R['residual']:.1e}, dim {R['dim']}, three-spin form {R['three_form']}")
d = R['three'][R['three_form']]['distances']
print(f"triple: AB {d['AB']:.4f}, BC {d['BC']:.4f}, AC {d['AC']:.4f} (nearest-neighbour distance 0.5)")
print('\n| probe | total <0|O+O|0> | lowest levels with share > 1e-4 (E - E0: share), 400 steps |')
print('|---|---|---|')
for name, p in P.items():
    pl = [x for x in poles(p, 400) if x[1] > 1e-4][:4]
    print(f"| {name} | {p['total']:.6e} | " + '; '.join(f'{x:.9f}: {w:.4%}' for x, w in pl) + ' |')
print('\nconvergence (largest change of the energy and share of the first 6 levels with share > 1e-6, 300 -> 400 steps):')
for name, p in P.items():
    a = [x for x in poles(p, 400) if x[1] > 1e-6][:6]; b = [x for x in poles(p, 300) if x[1] > 1e-6][:6]
    de = max(abs(x[0]-y[0]) for x, y in zip(a, b)); dw = max(abs(x[1]-y[1])/max(x[1], 1e-30) for x, y in zip(a, b))
    print(f'  {name}: dE {de:.1e}, relative d(share) {dw:.1e}')
tall = P['three:all']['total']
irs = [k for k in ('A1', 'A2', 'B1', 'B2', 'E1', 'E2') if f'three:{k}' in P]
print('\nirrep totals of the three-spin probe: ' + ', '.join(f"{k} {P[f'three:{k}']['total']:.6e}" for k in irs)
      + f"; sum {sum(P[f'three:{k}']['total'] for k in irs):.10e} vs unprojected {tall:.10e}")
A = P['three:A2']
for m in (300, 400):
    wA = at(poles(A, m), TARGET)*A['total']; wall = at(poles(P['three:all'], m), TARGET)*tall
    print(f"{m} steps: level {TARGET}: W (A2 run) {wA:.6e}, W (unprojected run) {wall:.6e}, share of the unprojected total "
          f"{wA/tall:.4%}, share of the A2 channel {wA/A['total']:.4%}")
print('\n| E - E0 | irrep | W = |<n|O|0>|^2 | share of the total |')
print('|---|---|---|---|')
pl = [x for x in poles(P['three:all'], 400) if x[1] > 1e-6][:10]
for x, w in pl:
    lab = [k for k in irs if at(poles(P[f'three:{k}'], 400), x)*P[f'three:{k}']['total'] > 1e-3*w*tall]
    print(f"| {x:.9f} | {'+'.join(lab) or '?'} | {w*tall:.6e} | {w:.4%} |")
for k in ('chir:A2', 'spin:E2'):
    if k in P:
        pl = [x for x in poles(P[k], 400) if x[1] > 1e-6][:1]
        print(f'{k}: first level {pl[0][0]:.9f} (share {pl[0][1]:.4%})')
