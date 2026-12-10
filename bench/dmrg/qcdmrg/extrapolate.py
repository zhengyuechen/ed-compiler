#!/usr/bin/env python3
"""Energy extrapolation of a probe64 run (--ladder b2): from the stage ends of sweeps.jsonl, E(M) against the two-site
variance Delta_2 and against disc_sum, each a least-squares line through the last --window stages (default 3), E_inf the
intercept.  The error bar (section B.1 of the 2b design): max(|E_inf(Delta_2) - E_inf(disc_sum)|, (E(M_max) - E_inf) / 2)
with E_inf the Delta_2 value; with a window of 2 stages the lines go exactly through both points and no error bar is given
(a 2-point extrapolation).

--energy H (default): E is <H> at the stage end (the penalty term excluded).  --energy pen: E = E_Davidson - lambda S (S + 1)
with E_Davidson = <H> + lambda <S^2> the energy of the engine MPO H + lambda S^2 and lambda the stage's penalty, a
variational upper bound of E(S) at every M; S is --target-s (default S_z of the run's sector).

The window must lie on one branch: it is invalid (valid false, the reasons listed, no E_inf) if a stage in it has the pulse
verdict BRANCH_JUMP, or <S^2> or n_f (the total f occupation) changes by more than --max-ds2 / --max-dnf (default 0.5)
between neighbouring stages of the window.  Lattice runs (bench/dmrg/qcdmrg/run_cylinder.py) write the rung density n(x)
(`nx`) instead of n_f: the window is also invalid if max_x |n_x - n_x(previous stage)| exceeds --max-dnx (default 0.01,
per rung so that it does not grow with L_x; a shifted stripe moves most rungs by about 0.1).  The default is calibrated on
the 4x4 torus L7 runs only (M2 report, section 5): neighbouring stages of the runs without a jump move n(x) by at most
2.4e-3 at one rung, the S jump of L7h N15 from M = 1000 to 2000 moves it by 2.1e-2; 0.01 is 4 times the former and still
catches the latter (0.05 did not).  The output then also lists
dnx_max and dnx_sum = sum_x |n_x - n_x(previous stage)| (None for the first stage of the window).  Stage ends without
`nx` (the active-space runs) are read as before.

    python bench/dmrg/qcdmrg/extrapolate.py RUN_DIR [RUN_DIR ...] [--window 3] [--energy H|pen] [--target-s S]
        [--max-ds2 0.5] [--max-dnf 0.5] [--max-dnx 0.01] [--json OUT]
"""
import argparse
import json
import os

import numpy as np


def read(path):
    """(header, stage ends with the variances) of a sweeps.jsonl."""
    header, rows = {}, []
    for line in open(path):
        r = json.loads(line)
        if 'header' in r:
            header = r['header']
        elif 'stage_end' in r and 'var2' in r:
            rows.append(r)
    return header, rows


def stages(path):
    return read(path)[1]


def line(x, y):
    """Intercept and slope of the least-squares line y = a + b x (exact through two points)."""
    A = np.stack([np.ones(len(x)), np.asarray(x, dtype=np.float64)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64), rcond=None)
    return float(a), float(b)


def nf_total(r):
    """Total f occupation of a stage end (sum of its n_f[s][k]), None if not measured."""
    return float(np.sum(r['nf'])) if 'nf' in r else None


def dnx(p, r):
    """(max_x, sum_x) of |n_x(r) - n_x(p)| between two stage ends with the rung density, None if one has none."""
    if 'nx' not in p or 'nx' not in r:
        return None
    d = np.abs(np.asarray(r['nx'], dtype=np.float64) - np.asarray(p['nx'], dtype=np.float64))
    return float(d.max()), float(d.sum())


def window_reasons(rows, max_ds2=0.5, max_dnf=0.5, max_dnx=0.01):
    """Why a window of stage ends is not on one branch (empty if it is)."""
    why = []
    for r in rows:
        if r.get('pulse', {}).get('verdict3') == 'BRANCH_JUMP':
            why.append(f"pulse verdict BRANCH_JUMP at M = {r['stage_end']}")
    for p, r in zip(rows, rows[1:]):
        d = r['S2'] - p['S2']
        if abs(d) > max_ds2:
            why.append(f"<S^2> changes by {d:+.3f} from M = {p['stage_end']} to {r['stage_end']}")
        n0, n1 = nf_total(p), nf_total(r)
        if n0 is not None and n1 is not None and abs(n1 - n0) > max_dnf:
            why.append(f"n_f changes by {n1 - n0:+.3f} from M = {p['stage_end']} to {r['stage_end']}")
        dx = dnx(p, r)
        if dx is not None and dx[0] > max_dnx:
            why.append(f"n(x) changes by {dx[0]:.3f} at one rung (sum {dx[1]:.3f}) from M = {p['stage_end']} to {r['stage_end']}")
    return why


def extrapolate(rows, last=3, energy='H', target_s=None, sz=None, max_ds2=0.5, max_dnf=0.5, max_dnx=0.01):
    rows = rows[-last:]
    M = [r['stage_end'] for r in rows]
    if energy == 'pen':
        S = target_s if target_s is not None else sz
        if S is None:
            raise ValueError('--energy pen needs --target-s (no sector in the header)')
        E = [r['E_dav'] - r['penalty']*S*(S + 1) for r in rows]
    else:
        S = None
        E = [r['H'] for r in rows]
    v2 = [r['var2'] for r in rows]
    ws = [r['disc_sum'] for r in rows]
    out = dict(M=M, energy=energy, target_s=S, E=E, H=[r['H'] for r in rows], penalty=[r.get('penalty', 0.0) for r in rows],
               var1=[r['var1'] for r in rows], var2=v2, disc_sum=ws, S2=[r['S2'] for r in rows], nf=[nf_total(r) for r in rows],
               verdict3=[r.get('pulse', {}).get('verdict3') for r in rows])
    if any('nx' in r for r in rows):
        d = [None] + [dnx(p, r) for p, r in zip(rows, rows[1:])]
        out.update(dnx_max=[x[0] if x else None for x in d], dnx_sum=[x[1] if x else None for x in d])
    why = window_reasons(rows, max_ds2, max_dnf, max_dnx)
    if len(rows) < 2:
        why.append('fewer than two stages')
    if why:
        return dict(out, valid=False, reasons=why)
    a2, b2 = line(v2, E)
    aw, bw = line(ws, E)
    res = dict(out, valid=True, E_inf_var2=a2, slope_var2=b2, E_inf_disc=aw, slope_disc=bw, E_inf=a2)
    if len(rows) == 2:
        return dict(res, err=None, note='2-point extrapolation, no error bar')
    return dict(res, err=max(abs(a2 - aw), 0.5*abs(E[-1] - a2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--window', '--last', dest='window', type=int, default=3, help='number of stage ends in the fit (>= 2)')
    ap.add_argument('--energy', choices=['H', 'pen'], default='H')
    ap.add_argument('--target-s', type=float, default=None)
    ap.add_argument('--max-ds2', type=float, default=0.5)
    ap.add_argument('--max-dnf', type=float, default=0.5)
    ap.add_argument('--max-dnx', type=float, default=0.01, help='lattice runs: largest change of n(x) at one rung')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    if a.window < 2:
        ap.error('--window must be at least 2')
    res = {}
    for d in a.runs:
        header, rows = read(os.path.join(d, 'sweeps.jsonl') if os.path.isdir(d) else d)
        sec = header.get('sector')
        sz = 0.5*(sec[0] - sec[1]) if sec else None
        r = extrapolate(rows, a.window, a.energy, a.target_s, sz, a.max_ds2, a.max_dnf, a.max_dnx)
        res[d] = r
        print(d)
        lab = '<H>' if a.energy == 'H' else f'E_pen - lambda S(S+1) (S = {r["target_s"]:g})'
        for i, M in enumerate(r['M']):
            nf = f"{r['nf'][i]:.4f}" if r['nf'][i] is not None else '-'
            dx = ''
            if 'dnx_max' in r:
                dx = f"  dn(x) max {r['dnx_max'][i]:.2e}" if r['dnx_max'][i] is not None else '  dn(x) max -'
            print(f"  M {M}: {lab} {r['E'][i]:.10f}  Delta_1 {r['var1'][i]:.3e}  Delta_2 {r['var2'][i]:.3e}  disc_sum "
                  f"{r['disc_sum'][i]:.3e}  <S^2> {r['S2'][i]:.3e}  n_f {nf}{dx}  pulse {r['verdict3'][i]}")
        if not r['valid']:
            print('  INVALID window: ' + '; '.join(r['reasons']))
        elif r['err'] is None:
            print(f"  E_inf (Delta_2) {r['E_inf_var2']:.8f}  E_inf (disc_sum) {r['E_inf_disc']:.8f}  ->  {r['E_inf']:.8f} "
                  f"({r['note']})")
        else:
            print(f"  E_inf (Delta_2) {r['E_inf_var2']:.8f}  E_inf (disc_sum) {r['E_inf_disc']:.8f}  ->  "
                  f"{r['E_inf']:.8f} +- {r['err']:.1e}")
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
