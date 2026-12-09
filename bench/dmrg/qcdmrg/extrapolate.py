#!/usr/bin/env python3
"""Energy extrapolation of a probe64 run (--ladder b2): from the stage ends of sweeps.jsonl, E(M) against the two-site
variance Delta_2 and against disc_sum, each a least-squares line through the last --last stages (default 3), E_inf the
intercept.  The error bar (section B.1 of the 2b design): max(|E_inf(Delta_2) - E_inf(disc_sum)|, (E(M_max) - E_inf) / 2)
with E_inf the Delta_2 value.  E is <H> at the stage end (the penalty term excluded).

    python bench/dmrg/qcdmrg/extrapolate.py RUN_DIR [RUN_DIR ...] [--last 3] [--json OUT]
"""
import argparse
import json
import os

import numpy as np


def stages(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if 'stage_end' in r and 'var2' in r:
            rows.append(r)
    return rows


def line(x, y):
    """Intercept and slope of the least-squares line y = a + b x (exact through two points)."""
    A = np.stack([np.ones(len(x)), np.asarray(x, dtype=np.float64)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64), rcond=None)
    return float(a), float(b)


def extrapolate(rows, last=3):
    rows = rows[-last:]
    M = [r['stage_end'] for r in rows]
    E = [r['H'] for r in rows]
    v2 = [r['var2'] for r in rows]
    ws = [r['disc_sum'] for r in rows]
    out = dict(M=M, E=E, var1=[r['var1'] for r in rows], var2=v2, disc_sum=ws, S2=[r['S2'] for r in rows],
               verdict3=[r.get('pulse', {}).get('verdict3') for r in rows])
    if len(rows) < 2:
        return dict(out, note='fewer than two stages')
    a2, b2 = line(v2, E)
    aw, bw = line(ws, E)
    err = max(abs(a2 - aw), 0.5*abs(E[-1] - a2))
    return dict(out, E_inf_var2=a2, slope_var2=b2, E_inf_disc=aw, slope_disc=bw, E_inf=a2, err=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--last', type=int, default=3)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    res = {}
    for d in a.runs:
        rows = stages(os.path.join(d, 'sweeps.jsonl') if os.path.isdir(d) else d)
        r = extrapolate(rows, a.last)
        res[d] = r
        print(d)
        for i, M in enumerate(r['M']):
            print(f"  M {M}: <H> {r['E'][i]:.10f}  Delta_1 {r['var1'][i]:.3e}  Delta_2 {r['var2'][i]:.3e}  disc_sum "
                  f"{r['disc_sum'][i]:.3e}  <S^2> {r['S2'][i]:.3e}  pulse {r['verdict3'][i]}")
        if 'E_inf' in r:
            print(f"  E_inf (Delta_2) {r['E_inf_var2']:.8f}  E_inf (disc_sum) {r['E_inf_disc']:.8f}  ->  "
                  f"{r['E_inf']:.8f} +- {r['err']:.1e}")
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
