#!/usr/bin/env python3
"""Round 3 of the DMRG GPU benchmark: v2, v3 (fixed rule), v3d, v3s (selector: tune / reuse) on one
H100, problem B (60-spin YC6, K = 0), S_z = 0 and S_z = 1.

    compare_r3.py <dir with r3_*.json and peaks.txt>

Rule as in compare.py: the time to a target is the elapsed time at the end of the first sweep whose energy is within
the target of the reference; S_z = 0 against -26.64456 (block2 SU(2), extrapolated), S_z = 1 against the lowest S_z = 1
energy of any run in the directory (not an independent reference; stated in the output).  peaks.txt: "<run name>
<peak MiB>" per line, from the nvidia-smi samples of job.sh (what the cupy pool holds, not what is in use)."""
import sys, os, re, json, glob

d = sys.argv[1]; REF0 = -26.64456; T = (1e-3, 3e-4, 1e-4, 3e-5)
peaks = {}
if os.path.exists(os.path.join(d, 'peaks.txt')):
    for line in open(os.path.join(d, 'peaks.txt')):
        if line.split():
            peaks[line.split()[0]] = int(line.split()[1])
runs = []
for f in sorted(glob.glob(os.path.join(d, 'r3_*.json'))):
    name = os.path.basename(f)[3:-5]; m = re.match(r'(gpu\w+?)_D(\d+)_(?:Sz(\d))?_?(.*)', name); j = json.load(open(f)); s = j['summary']
    if s['tag'] == 'startup':
        continue
    runs.append(dict(name=name, v=s['version'][4:], D=s['D'], Sz=s['nup']-30, tag=re.sub(r'_?seed\d+', '', m.group(4)), seed=s.get('seed', 0), E=s['E'], total=s['total_seconds'],
                     sweeps=[(r['elapsed'], r['E']) for r in j['sweeps']], moves=s['seconds_by_part']['moves'], detail=s.get('moves_detail', {}),
                     sel=s.get('selector'), peak=next((v for k, v in peaks.items() if k.endswith(name)), None)))
ref = {0: REF0, 1: min(r['E'] for r in runs if r['Sz'] == 1)}
first = lambda r, t: next((e for e, E in r['sweeps'] if E <= ref[r['Sz']] + t), None)
fmt = lambda x: f'{x:.0f}' if x is not None else '–'
label = lambda r: {'v2': 'v2', 'v3': 'v3, fixed rule', 'v3d': 'v3d, heavy blocks all on the device', 'v3s': 'v3s, selector'}[r['v']] + \
    (f' ({r["tag"]})' if r['tag'] else '') + (f' [seed {r["seed"]}]' if r['seed'] else '')
order = {'v2': 0, 'v3': 1, 'v3d': 2, 'v3s': 3}
for D in sorted({r['D'] for r in runs}, reverse=True):
    for Sz in (0, 1):
        rs = sorted((r for r in runs if r['D'] == D and r['Sz'] == Sz), key=lambda r: (order[r['v']], r['seed'], r['tag'] != 'tune', r['tag']))
        if not rs:
            continue
        print(f'\n### D = {D}, S_z = {Sz} ({"singlet" if Sz == 0 else "triplet"}); reference {ref[Sz]:.8f}' + ('' if Sz == 0 else ' (lowest S_z = 1 energy of the round)'))
        print('| version | final energy | error | whole run | time to ' + ' / '.join(f'{t:.0e}' for t in T) + ' | moves | of which factorisation | peak device memory |')
        print('|---|---|---|---|---|---|---|---|')
        for r in rs:
            fac = sum(v for k, v in r['detail'].items() if k in ('mv_host_svd', 'mv_gram_cholesky', 'mv_small_svd', 'mv_fallback', 'mv_factor_dev'))
            print(f"| {label(r)} | {r['E']:.8f} | {r['E']-ref[Sz]:.1e} | {r['total']:.1f} s | " + ' / '.join(fmt(first(r, t)) for t in T) + f" s | {r['moves']:.1f} s | {fac:.1f} s | "
                  + (f"{r['peak']/1024:.1f} GiB" if r['peak'] else '–') + ' |')
print('\n### selector runs')
for r in runs:
    if r['sel']:
        s = r['sel']; print(f"- D = {r['D']}, S_z = {r['Sz']}, {r['tag']}: {s['status']}; classes {s['classes']} ({s['decided']} decided); timed batches {s['timed_batches']} "
                            f"({s['timed_blocks']} blocks, {s['seconds_in_timed_batches']:.2f} s, {s['seconds_above_best_route']:.2f} s above the best route)")
last = [r for r in runs if r['sel'] and r['tag'] == 'reuse']
if last:
    r = max(last, key=lambda r: r['D']); print(f"\nchoices after D = {r['D']}, S_z = {r['Sz']}:")
    for k, v in r['sel']['choices'].items():
        print(f'- {k}: {v}')
