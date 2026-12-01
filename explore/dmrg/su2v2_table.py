#!/usr/bin/env python3
"""Time to a common energy precision for the su2_gpu_v2 acceptance runs (su2v2_bench.py JSON files).

    su2v2_table.py DIR

Per sector (D, S, K): reference E_ref = the lowest final energy over all runs of that sector; for each run the wall time
(elapsed from the engine's construction, at the end of the sweep) of the first sweep with E - E_ref <= tol, for tol =
1e-3, 1e-4, 1e-5, 2e-6; then the final energy, true residual of the centre tensor, pool peak and device / host
factorised blocks.  Run labels from the file names: clean1, patch1, patch2, hs_clean1, hs_patch2hostsvd."""
import sys, os, glob, json, re

TOLS = (1e-3, 1e-4, 1e-5, 2e-6)
runs = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*'))):
    b = os.path.basename(f)
    m = re.search(r'(hs_)?(clean1|patch1|patch2hostsvd|patch2)_D(\d+)_S(\d)', b)
    if not m:
        continue
    d = json.load(open(f))
    if 'true_residual' not in d:
        continue
    lab = ('hs_' if m.group(1) else '') + m.group(2); key = (int(m.group(3)), int(m.group(4)))
    runs.setdefault(key, {})[lab] = d
for (D, S2), rs in sorted(runs.items()):
    Eref = min(d['sweeps'][-1]['E'] for d in rs.values())
    print(f'\nD = {D}, S = {S2/2:g}, K = 0: E_ref = {Eref:.10f} (lowest final energy of {len(rs)} runs)')
    print('  run                  version      ' + ''.join(f'  t(<={t:.0e})' for t in TOLS) + '   wall     E_final - E_ref   residual   pool GB   blocks dev/host')
    for lab, d in rs.items():
        hits = []
        for t in TOLS:
            h = next((r['elapsed'] for r in d['sweeps'] if r['E'] - Eref <= t), None); hits.append(f'{h:10.1f} s' if h is not None else '      none')
        print(f'  {lab:20s} {d["version"]:11s}' + ''.join(f'  {h}' for h in hits) + f'  {d["wall_seconds"]:7.1f}   {d["sweeps"][-1]["E"]-Eref:12.2e}   {d["true_residual"]:.2e}   {d["peak_pool_gb"]:6.2f}   '
              + (f'{d["blocks_dev"]}/{d["blocks_host"]}' if d.get('blocks_dev') is not None else '-'))
