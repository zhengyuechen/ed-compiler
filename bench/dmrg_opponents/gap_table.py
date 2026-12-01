#!/usr/bin/env python3
"""Time to the gap of the 60-spin YC6 on one H100: v3 (K = 0 given), ITensorMPS.jl, YASTN.

    gap_table.py <kagome gapped/results dir> > table.md

For every code and run: the first sweep at which the singlet (S_z = 0) and the triplet (S_z = 1) energy are within tol of
the reference, the time of that state up to the end of that sweep, and T(tol) = start-up + t_singlet(tol) + t_triplet(tol)
("stop each state at its target").  With both errors in [0, tol) the error of the difference is below tol as well.
References: singlet -26.64456 (block2 SU(2), extrapolated); triplet -26.50886226 (lowest S_z = 1 value of any run, v3 at
D = 2400 seed 2; not independent).  ITensor's triplet line prints <H + (S_z - 1)^2>, an upper bound of <H> (used as is)."""
import sys, os, re, json, glob

ES, ET = -26.64456, -26.50886226
TOLS = (1e-3, 3e-4, 1e-4)
root = sys.argv[1]


def first(rows, ref, tol):
    """rows: [(sweep, D, E, seconds of the sweep, elapsed of this state)] -> (sweep, elapsed) or None"""
    return next(((s, el) for s, D, E, t, el in rows if E - ref < tol), None)


def full_d_sweep(rows):
    D = max(r[1] for r in rows); t = [r[3] for r in rows if r[1] == D]
    return D, sum(t)/len(t), len(t)


runs = []          # dict(code, setting, D, startup, compile, singlet rows, triplet rows, note)

# ---- v3: bench60.py JSON, one state per run; elapsed from the construction of the engine
r3 = os.path.join(root, '2026-11-23_dmrg-gpu-r3')
for D in (1200, 2400):
    for seed in (0, 1, 2):
        suf = '' if seed == 0 else f'_seed{seed}'
        fs, ft = (os.path.join(r3, f'r3_gpu3_D{D}_Sz{z}{suf}.json') for z in (0, 1))
        if not (os.path.exists(fs) and os.path.exists(ft)):
            continue
        conv = lambda f: [(r['sweep'], r['D'], r['E'], r['seconds'], r['elapsed']) for r in json.load(open(f))['sweeps']]
        runs.append(dict(code='v3 (ours), K = 0 given', setting=f'standard schedule, seed {seed}', D=D, startup=0.0, compile=0.0, s=conv(fs), t=conv(ft),
                         note='start-up = Python imports, not timed (a few seconds); kernels from warm caches'))

# ---- ITensor: lines "  singlet sweep  N D=  ...: E = x | t s (state S, process P) | largest bond B"
pat = re.compile(r'^\s+(singlet|triplet) sweep\s+(\d+) D=\s*(\d+): E = (\S+) \|\s+(\S+) s \(state\s+(\S+), process\s+(\S+)\)')
itn = os.path.join(root, '2026-11-24_dmrg-opponents', 'itensor')


def read_itn(f):
    blocks = {}; cur = None; first_process = {}
    for line in open(f):
        if line.startswith('== '):
            cur = line[3:].strip(); blocks[cur] = {'singlet': [], 'triplet': []}
        m = pat.match(line)
        if m and cur:
            st, sw, D, E, t, el, pr = m.groups(); blocks[cur][st].append((int(sw), int(D), float(E), float(t), float(el)))
            first_process.setdefault((cur, st), float(pr) - float(el))
    return blocks, first_process


b1, p1 = read_itn(os.path.join(itn, 'itn-4680657.out'))
b2, p2 = read_itn(os.path.join(itn, 'itn2-4680950.out')) if os.path.exists(os.path.join(itn, 'itn2-4680950.out')) else ({}, {})
for key, blk in b1.items():
    if not key.startswith('60 spins'):
        continue
    D = int(key.split('D = ')[1]); start = p1[(key, 'singlet')]
    runs.append(dict(code='ITensorMPS.jl 0.4.2 + CUDA, dense', setting='T2 schedule; triplet from a random MPS', D=D, startup=start, compile=49.0, s=blk['singlet'], t=blk['triplet'],
                     note='start-up = process clock at the first sweep (MPO, load of CUDA); sweep 1 of the first state holds ~49 s of compilation'))
    k2 = f'60 spins, D = {D}'
    if k2 in b2 and b2[k2]['triplet']:
        runs.append(dict(code='ITensorMPS.jl 0.4.2 + CUDA, dense', setting='T2 schedule; triplet from a product state with S_z = 1 (singlet of the run above)', D=D,
                         startup=start, compile=49.0, s=blk['singlet'], t=b2[k2]['triplet'], note='triplet from job 4680950; its own compilation not counted twice'))

# ---- YASTN: blocks "== D = 1200, ncv 3", lines "  sweep  N D=  ...: E = x | t s (elapsed S) | ... | 2Sz=0 state 0"
ypat = re.compile(r'^\s+sweep\s+(\d+) D=\s*(\d+): E = (\S+) \|\s+(\S+) s \(elapsed\s+(\S+)\).*2Sz=(\d+) state 0')
spat = re.compile(r'before the first sweep in total (\S+) s')
yf = os.path.join(root, '2026-11-24_dmrg-opponents', 'yastn', 'yastn-full-4680903.out')
if os.path.exists(yf):
    cur = None; blocks = {}
    for line in open(yf):
        if line.startswith('== '):
            cur = line[3:].strip(); blocks[cur] = {'0': [], '2': [], 'startup': 0.0}
        m = spat.search(line)
        if m and cur and not blocks[cur]['startup']:
            blocks[cur]['startup'] = float(m.group(1))
        m = ypat.match(line)
        if m and cur:
            sw, D, E, t, el, z = m.groups(); blocks[cur][z].append((int(sw), int(D), float(E), float(t), float(el)))
    for key, blk in blocks.items():
        D = int(key.split('D = ')[1].split(',')[0])
        runs.append(dict(code='YASTN 2.0, torch + CUDA, U(1)', setting=f'no_fusion, SVD on the host, Lanczos size {key.split("ncv ")[1]}', D=D, startup=blk['startup'], compile=0.0,
                         s=blk['0'], t=blk['2'], note='start-up = imports + MPO + initial state'))

print('# Time to the gap of the 60-spin YC6 on one H100 (job numbers in the notes below)\n')
print(f'References: singlet {ES}, triplet {ET} (not independent). T = start-up + singlet time to its target + triplet time to its target; '
      '"–" = not reached in the run. Per sweep = mean time of the sweeps at the final D.\n')
print('| code | setting | D | per sweep at D | singlet: sweep (s) at 1e-3 / 3e-4 / 1e-4 | triplet: sweep (s) at 1e-3 / 3e-4 / 1e-4 | T(1e-3) | T(3e-4) | T(1e-4) | final errors S / T |')
print('|---|---|---|---|---|---|---|---|---|---|')
out = []
for r in runs:
    D, per, n = full_d_sweep(r['s'] + r['t'])
    fs = [first(r['s'], ES, t) for t in TOLS]; ft = [first(r['t'], ET, t) for t in TOLS]
    cell = lambda v: f'{v[0]} ({v[1]:.0f})' if v else '–'
    T = [r['startup'] + a[1] + b[1] if a and b else None for a, b in zip(fs, ft)]
    Tc = lambda x: (f'{x:.0f} s' + (f' ({x - r["compile"]:.0f})' if r['compile'] else '')) if x is not None else '–'
    print(f'| {r["code"]} | {r["setting"]} | {D} | {per:.1f} s | {" / ".join(cell(v) for v in fs)} | {" / ".join(cell(v) for v in ft)} | {Tc(T[0])} | {Tc(T[1])} | {Tc(T[2])} | '
          f'{r["s"][-1][2] - ES:.1e} / {r["t"][-1][2] - ET:.1e} |')
    out.append(dict(code=r['code'], setting=r['setting'], D=D, per_sweep=per, singlet=fs, triplet=ft, T=T, startup=r['startup'], compile=r['compile']))
print('\nT in brackets: without the ~49 s of Julia compilation. Notes per code:')
for c in dict.fromkeys(r['code'] for r in runs):
    print(f'- {c}: ' + next(r['note'] for r in runs if r['code'] == c) + '.')
print('- v3 runs: results/2026-11-23_dmrg-gpu-r3 (r3_gpu3_*), K = 0 given in advance; finding the momentum costs 2.9x with all three momenta, ~2x using the '
      'K = 1/2 degeneracy (v3_momenta/, job 4680653). ITensor: jobs 4680657, 4680950. YASTN: job 4680903 (setting from pilot 4680780). '
      'ITensor and YASTN do not use the momentum around the cylinder; ITensor uses no symmetry at all.')
json.dump(out, open(os.path.join(root, '2026-11-24_dmrg-opponents', 'gap_table.json'), 'w'), indent=1)
