#!/usr/bin/env python3
"""Singlet partners at momenta that differ by (pi, 0) on an even-by-odd kagome torus, from levels_run.py output.

    pairs_post.py <out.json> <directory with the .jsonl files>

Torus (4,0),(0,3): 36 sites.  Records of N_up = N/2 give the lowest levels of every block; spin flip +1 (N/2 even) holds
even total spin, -1 odd total spin.  Records of N_up = N/2 + 2 give the lowest level with S >= 2 at every momentum.
  E0: lowest level;  triplet gap: lowest flip-odd level - E0 (by momentum and over all momenta);
  singlets at a momentum: the flip-even levels of all its blocks, merged and sorted, one entry per block level;
    they are singlets as long as they lie below the lowest S >= 2 level of that momentum;
  complete_below: the lowest of the highest levels returned by the blocks of the momentum (the merged list is complete
    up to there);
  pairs k <-> k + (pi, 0): j-th singlet against j-th singlet, for every j with one member at or below half the triplet
    gap; D = the largest difference, with its momentum pair and j."""
import sys, os, json, glob, math
import numpy as np

out, directory = sys.argv[1], sys.argv[2]
recs = {}
for f in sorted(glob.glob(os.path.join(directory, '*.jsonl'))):
    for line in open(f):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        key = (r['nup'], r['block'])
        if key not in recs or len(r['E']) > len(recs[key]['E']):          # keep the run with more levels
            recs[key] = r
N = next(iter(recs.values()))['N']
kkey = lambda r: (round(r['k_over_pi'][0] % 2, 4), round(r['k_over_pi'][1] % 2, 4))
even = [r for (nup, _), r in recs.items() if nup == N//2 and r['flip'] == 1]
odd = [r for (nup, _), r in recs.items() if nup == N//2 and r['flip'] == -1]
quint = [r for (nup, _), r in recs.items() if nup == N//2+2]
E0 = min(r['E'][0] for r in even)
trip = {}
for r in odd:
    trip[kkey(r)] = min(trip.get(kkey(r), 1e9), r['E'][0]-E0)
gap = min(trip.values()); cut = gap/2
q2 = {}
for r in quint:
    q2[kkey(r)] = min(q2.get(kkey(r), 1e9), r['E'][0]-E0)
sing, complete, nblocks = {}, {}, {}
for r in even:
    k = kkey(r)
    sing.setdefault(k, []).extend((e-E0, r['irrep'], r['block']) for e in r['E'])
    complete[k] = min(complete.get(k, 1e9), r['E'][-1]-E0)
    nblocks[k] = nblocks.get(k, 0)+1
for k in sing:
    sing[k].sort()
print(f'N = {N}, E0 = {E0:.9f}; triplet gap {gap:.9f} (half: {cut:.9f}); lowest triplet by momentum: ' +
      ', '.join(f'({k[0]:g}, {k[1]:g}) pi: {v:.6f}' for k, v in sorted(trip.items())))
print('lowest S >= 2 level by momentum: ' + (', '.join(f'({k[0]:g}, {k[1]:g}) pi: {v:.4f}' for k, v in sorted(q2.items())) or 'not available'))
for k in sorted(sing):
    lv = [e for e, _, _ in sing[k] if e <= complete[k]+1e-12]
    print(f"k = ({k[0]:g}, {k[1]:g}) pi: {nblocks[k]} block(s), list complete below {complete[k]:.6f}, {sum(e <= cut for e in lv)} singlets at or below half the gap: "
          + ' '.join(f'{e:.6f}' for e in lv[:14]))

def partner(k):
    kp = (round((k[0]+1) % 2, 4), k[1])
    if kp in sing:
        return kp
    km = (round((-kp[0]) % 2, 4), round((-kp[1]) % 2, 4))               # the twofold rotation maps k to -k
    return km if km in sing else None

res, seen, best = [], set(), None
for k in sorted(sing):
    kp = partner(k)
    if kp is None or (kp, k) in seen or (k, kp) in seen:
        continue
    seen.add((k, kp))
    a = [e for e, _, _ in sing[k]]; b = [e for e, _, _ in sing[kp]]
    rows, ok = [], True
    j = 0
    while True:
        if j >= len(a) or j >= len(b):
            ok = ok and not (j < len(a) and a[j] <= cut) and not (j < len(b) and b[j] <= cut) and min(complete[k], complete[kp]) > cut
            break
        if min(a[j], b[j]) > cut:
            break
        sure = a[j] <= complete[k]+1e-12 and b[j] <= complete[kp]+1e-12
        ok = ok and sure
        rows.append(dict(j=j+1, e_k=a[j], e_kp=b[j], diff=abs(a[j]-b[j]), complete=bool(sure)))
        j += 1
    same = k == kp
    D = max((r['diff'] for r in rows), default=0.0)
    res.append(dict(k=list(k), partner=list(kp), same_star=same, pairs=rows, D=D, all_levels_known=bool(ok)))
    print(f"pair ({k[0]:g}, {k[1]:g}) pi <-> ({kp[0]:g}, {kp[1]:g}) pi{' (the same star: equal by the twofold rotation)' if same else ''}: {len(rows)} levels, largest difference {D:.6f}"
          + ('' if ok else '   [some levels beyond the returned lists: more levels needed]'))
    for r in rows:
        print(f"     j = {r['j']:2d}: {r['e_k']:.9f}  {r['e_kp']:.9f}  difference {r['diff']:.9f}{'' if r['complete'] else '  (*)'}")
    if not same and rows:
        jm = max(rows, key=lambda r: r['diff'])
        if best is None or jm['diff'] > best[0]:
            best = (jm['diff'], k, kp, jm['j'])
if best:
    print(f"D = {best[0]:.9f} at ({best[1][0]:g}, {best[1][1]:g}) pi <-> ({best[2][0]:g}, {best[2][1]:g}) pi, j = {best[3]}")
json.dump(dict(N=N, E0=E0, triplet_gap=gap, cutoff=cut, triplet_by_momentum={str(list(k)): v for k, v in trip.items()},
               s2_by_momentum={str(list(k)): v for k, v in q2.items()}, complete_below={str(list(k)): v for k, v in complete.items()},
               singlets={str(list(k)): [[e, ir, b] for e, ir, b in v] for k, v in sing.items()}, pairs=res,
               D=(dict(value=best[0], k=list(best[1]), partner=list(best[2]), j=best[3]) if best else None)), open(out, 'w'), indent=1)
