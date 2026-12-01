#!/usr/bin/env python3
"""Table of a benchmark round from the JSON files of bench60.py and the nvidia-smi samples of job.sh.

    compare.py <res dir> <out dir with *.mem> <prefix> <mem prefix> <memhook prefix>      e.g. compare.py res out r2_ '' r2mem_

Rows: every <prefix><version>_D<D>_Sz<s>.json (or <prefix><version>_D<D>.json = S_z 0).  Time to a target: first sweep
whose energy is within the target of the reference: S_z = 0 against -26.64456 (block2 SU(2), extrapolated); S_z = 1
against the lowest S_z = 1 energy of the round (a reference from these runs, stated in the output).  Peak device
memory: largest nvidia-smi sample of the run (all process memory, comparable between codes) and, where a MEMHOOK run
exists, the largest amount in use in the cupy pool (what the arrays need at once)."""
import sys, os, re, json, glob

res, outd, pre, mpre, hpre = sys.argv[1:6]
REF0 = -26.64456; T = (1e-3, 3e-4, 1e-4); runs = {}
for f in sorted(glob.glob(os.path.join(res, pre + '*.json'))):
    m = re.match(re.escape(pre) + r'(\w+?)_D(\d+)(?:_Sz(\d))?\.json$', os.path.basename(f))
    if m:
        d = json.load(open(f)); runs[(m.group(1), int(m.group(2)), int(m.group(3) or 0))] = d
ref1 = min((d['summary']['E'] for (v, D, s), d in runs.items() if s == 1), default=None)


def peak_smi(v, D, s):
    for name in (f'{mpre}_{v}_D{D}_Sz{s}', f'{mpre}_{v}_D{D}') if s == 0 else (f'{mpre}_{v}_D{D}_Sz{s}',):
        g = [x for x in glob.glob(os.path.join(outd, f'*{name}.mem')) if '_mem_' not in os.path.basename(x)]   # not the MEMHOOK runs
        if g:
            return max(int(x) for x in open(g[0]).read().split() if x.strip().isdigit())/1024
    return None


def peak_use(v, D):
    f = os.path.join(res, f'{hpre}{v}_D{D}.json')
    return json.load(open(f))['summary'].get('peak_in_use_GiB') if os.path.exists(f) else None


print(f'reference S_z = 0: {REF0} (block2 SU(2)); reference S_z = 1: {ref1} (lowest S_z = 1 energy of this round)')
print('| version | D | S_z | energy | error | total | sweep with expansion / closing | time to 1e-3 / 3e-4 / 1e-4 | peak device memory (nvidia-smi) | in use (pool) | environments | moves |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for (v, D, s), d in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
    S = d['summary']; ref = REF0 if s == 0 else ref1
    tt = [next((r['elapsed'] for r in d['sweeps'] if r['E'] <= ref + t), None) for t in T]
    pu = peak_use(v, D) if s == 0 else None; ps = peak_smi(v, D, s); bp = S.get('seconds_by_part', {})
    print(f"| {v} | {D} | {s} | {S['E']:.8f} | {S['E']-ref:.2e} | {S['total_seconds']:.1f} s | {S['sweep_seconds_expansion']:.1f} / {S['sweep_seconds_closing']:.1f} s | "
          + ' / '.join(f'{x:.0f}' if x else '–' for x in tt) + ' s | ' + (f'{ps:.1f} GiB' if ps else '–') + ' | ' + (f'{pu:.1f} GiB' if pu else '–')
          + f" | {bp.get('environments', 0):.1f} s | {bp.get('moves', 0):.1f} s |")
print()
for v, D in sorted({(v, D) for (v, D, s) in runs}):
    if (v, D, 0) in runs and (v, D, 1) in runs:
        print(f"gap {v} D={D}: E(S_z=1, K=0) - E(S_z=0, K=0) = {runs[(v, D, 1)]['summary']['E'] - runs[(v, D, 0)]['summary']['E']:.6f}")
