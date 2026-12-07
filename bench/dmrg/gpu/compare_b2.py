#!/usr/bin/env python3
"""Problem B (60-spin YC6, 7 rings): our GPU codes against block2 SU(2), by the time to reach an energy error.

    compare_b2.py <block2 log> <dir with r2_v2_*.json> [S1:]<su2 GPU log> [...]     (S1: marks a log of S = 1 runs)

Rule (the same as compare.py): the time to a target is the elapsed time at the end of the first sweep whose energy is
within the target of the reference; S = 0 against -26.64456 (block2 SU(2), extrapolated), S = 1 against the lowest
S = 1 / S_z = 1 energy found by any code here (stated in the output).  "best over runs" is the smallest such time
over the runs of one code (each run = one bond dimension and its fixed schedule), i.e. the time of the run one would
have chosen knowing the answer; the whole-run columns give what a single run costs to its own convergence.
block2 log: the output of b2-su2-bench.sbatch (sweep lines, then a JSON line per run, then a /usr/bin/time line)."""
import sys, re, json, glob, os

REF0 = -26.64456; T = (1e-3, 3e-4, 1e-4, 3e-5)


def block2_runs(path):
    runs, sw = [], []
    for line in open(path):
        m = re.match(r'Time elapsed =\s+([\d.]+) \| E =\s+(-?[\d.]+)', line)
        if m:
            sw.append((float(m.group(1)), float(m.group(2))))
        elif line.startswith('{'):
            d = json.loads(line); runs.append(dict(code='block2 SU(2)', hw=f"CPU, {d['threads']} threads", D=d['multiplets'], S=d['S'],
                                                   E=d['E'], total=d['wall_seconds'], sweeps=sw, mem=None)); sw = []
        elif line.startswith('wall ') and runs:
            runs[-1]['mem'] = int(re.search(r'peak RSS (\d+)', line).group(1))/1024**2   # GiB of host memory
    return runs


def ours_v2(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(d, 'r2_v2_D*_Sz*.json'))):
        m = re.search(r'_D(\d+)_Sz(\d)', f); j = json.load(open(f))
        runs.append(dict(code='ours v2 (S_z, k)', hw='1 H100', D=int(m.group(1)), S=int(m.group(2)), E=j['summary']['E'],
                         total=j['summary']['total_seconds'], sweeps=[(r['elapsed'], r['E']) for r in j['sweeps']], mem=None))
    return runs


def ours_su2(arg):
    S, path = (1, arg[3:]) if arg.startswith('S1:') else (0, arg); runs, sw = [], []
    for line in open(path):
        m = re.search(r'sweep\s+\d+ D=\s*(\d+): E = (-?[\d.]+) .*elapsed\s+([\d.]+)', line)
        if m:
            sw.append((float(m.group(3)), float(m.group(2)))); D = int(m.group(1))
        m = re.search(r'peak device memory \(nvidia-smi\) (\d+) MiB', line)
        if m and sw:
            if sw[-1][1] < -20:   # the 60-spin problem only (a log may start with the 18-spin checks)
                runs.append(dict(code='ours (j, k) SU(2)', hw='1 H100', D=D, S=S, E=sw[-1][1], total=sw[-1][0], sweeps=sw,
                                 mem=int(m.group(1))/1024))
            sw = []
    return runs


runs = block2_runs(sys.argv[1]) + ours_v2(sys.argv[2])
for p in sys.argv[3:]:
    runs += ours_su2(p)
ref = {0: REF0, 1: min(r['E'] for r in runs if r['S'] == 1)}
first = lambda r, t: next((e for e, E in r['sweeps'] if E <= ref[r['S']] + t), None)
fmt = lambda x: f'{x:.0f}' if x is not None else '–'
for S in (0, 1):
    print(f'\n### S = {S}  (reference {ref[S]:.8f}' + (', block2 SU(2) extrapolated)' if S == 0 else ', lowest S = 1 energy of any run here)'))
    print('| code | hardware | D (states or multiplets) | final energy | error | whole run | time to ' + ' / '.join(f'{t:.0e}' for t in T) + ' | memory |')
    print('|---|---|---|---|---|---|---|---|')
    for r in sorted((r for r in runs if r['S'] == S), key=lambda r: (r['code'], r['D'])):
        print(f"| {r['code']} | {r['hw']} | {r['D']} | {r['E']:.8f} | {r['E']-ref[S]:.1e} | {r['total']:.0f} s | "
              + ' / '.join(fmt(first(r, t)) for t in T) + ' s | ' + (f"{r['mem']:.1f} GiB" if r['mem'] else '–') + ' |')
    print('\nbest over runs (time to ' + ' / '.join(f'{t:.0e}' for t in T) + '):')
    for code in sorted({r['code'] for r in runs if r['S'] == S}):
        best = []
        for t in T:
            c = [(first(r, t), r['D']) for r in runs if r['S'] == S and r['code'] == code and first(r, t) is not None]
            best.append(f'{min(c)[0]:.0f} s (D {min(c)[1]})' if c else '–')
        print(f'- {code}: ' + ' / '.join(best))
