#!/usr/bin/env python3
"""Disorder averages of thermo_run.py --disorder output: one file per (sigma, realization), named
<prefix>_s<SIGMA>_r<NN>.jsonl.  Per realization the thermodynamics of thermo_post.py (no --fix) on a T x h grid; per
sigma the mean over realizations, their spread (standard deviation) and the standard error of the mean (spread /
sqrt(n), which contains the FTLM noise of every realization); for every pair of sigmas, the paired difference over the
realizations both have (same base draws u_b, same start vectors) with its standard error; and the mean typicality error
of a single realization (FTLM noise alone).  Units: T and h in J_z, quantities per site (C, S, chi, m = <M>/(N/2)).

Usage: disorder_post.py out.json <prefix> [--T lo:hi:n[,lo:hi:n]] [--h h1,h2,..] [--sigmas 0.05,0.10,...]"""
import sys, os, re, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thermo_post as tp

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('prefix')
ap.add_argument('--T', default='0.05:10:60,0.1:1:120'); ap.add_argument('--h', default='0,0.5,1,1.665,3')
ap.add_argument('--sigmas', default='')
a = ap.parse_args()
T = np.unique(np.concatenate([np.geomspace(float(lo), float(hi), int(n)) for lo, hi, n in (g.split(':') for g in a.T.split(','))]))
H = [float(v) for v in a.h.split(',')]
files = {}
for f in glob.glob(a.prefix + '_s*_r[0-9][0-9].jsonl'):
    m = re.search(r'_s([0-9.]+)_r(\d\d)\.jsonl$', f)
    files.setdefault(m.group(1), {})[int(m.group(2))] = f
sig = sorted(files, key=float) if not a.sigmas else a.sigmas.split(',')
Q = ('E', 'C', 'S', 'chi', 'm')
from nou1_records import check_paths, export
if len(set(map(float, sig))) != len(sig):
    ap.error('duplicate disorder strength')
check_paths([a.out] + [p for group in files.values() for p in group.values()], None)
family, pairing, provenance = None, {}, {}
per = {}                                                            # sigma -> r -> (values, typicality errors) arrays (h, q, T)
for s in sig:
    per[s] = {}
    for r, f in sorted(files.get(s, {}).items()):
        try:
            d = tp.load([f])
        except tp.IncompleteTrace as ex:
            print(f'skip {f}: {ex}', file=sys.stderr); continue
        run = d.run
        if not run or not run['disorder'] or run['disorder'][:2] != [float(s), r]:
            ap.error(f'unverified or mislabeled realization in {f}')
        fixed = {k: v for k, v in run.items() if k not in ('seed', 'operator', 'disorder', 'realization')}
        fixed['draw_seed'] = run['disorder'][2]
        if family is None:
            family = fixed
        if fixed != family:
            ap.error(f'incompatible disorder ensembles in {f}')
        key = [run['realization'], run['seed']]
        if pairing.setdefault(r, key) != key:
            ap.error(f'unpaired disorder vectors in {f}')
        provenance[f] = run
        v = np.array([[d.thermo(T, h)[0][q] for q in Q] for h in H]); e = np.array([[d.thermo_err(T, h)[q] for q in Q] for h in H])
        per[s][r] = (v, e)
    print(f'sigma {s}: {len(per[s])} complete realizations', file=sys.stderr)
out = dict(T=T.tolist(), h=H, quantities=list(Q), sigmas={}, paired={},
           note='per site; T, h in units of J_z; mean over realizations, spread = std over realizations, se = spread/sqrt(n); '
                'ftlm_se = mean typicality error of one realization; paired: mean and se of [X_r(s2) - X_r(s1)] over common r')
for s in sig:
    if not per[s]:
        continue
    V = np.array([v for v, _ in per[s].values()]); E = np.array([e for _, e in per[s].values()]); n = len(V)
    out['sigmas'][s] = dict(n=n, realizations=sorted(per[s]), mean=V.mean(0).tolist(), spread=(V.std(0, ddof=1) if n > 1 else 0*V[0]).tolist(),
                            se=((V.std(0, ddof=1)/np.sqrt(n)) if n > 1 else 0*V[0]).tolist(), ftlm_se=E.mean(0).tolist())
for i, s1 in enumerate(sig):
    for s2 in sig[i+1:]:
        common = sorted(set(per[s1]) & set(per[s2]))
        if len(common) < 2:
            continue
        Dv = np.array([per[s2][r][0] - per[s1][r][0] for r in common])
        out['paired'][f'{s2}-{s1}'] = dict(n=len(common), mean=Dv.mean(0).tolist(), se=(Dv.std(0, ddof=1)/np.sqrt(len(common))).tolist())
if not provenance:
    ap.error('no complete, authenticated realizations')
out['runs'] = provenance
export(a.out, out)
print('wrote', a.out, file=sys.stderr)
