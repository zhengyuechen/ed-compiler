#!/usr/bin/env python3
"""Sector-parallel scan: every (S, K) sector of the su2ed singlet/triplet scan runs in its own process on its own GPU
(no communication between cards).  Largest sectors first; at most one process per card.
usage: scan_parallel.py <A1x> <A1y> <A2x> <A2y> <name> <ngpu> [S list, default 0,1]
Prints one line per sector, the gap and the wall time; JSON line at the end."""
import json, os, re, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import su2ed_proto as S

A = [int(x) for x in sys.argv[1:5]]; name = sys.argv[5]; ngpu = int(sys.argv[6])
spins = [int(x) for x in sys.argv[7].split(',')] if len(sys.argv) > 7 else [0, 1]
E0 = S.KagomeSU2((A[0], A[1]), (A[2], A[3]))
P = E0.part
ks = []
for K in range(P.nk):
    if P.neg[K] not in ks:
        ks.append(K)
jobs = []
for St in spins:
    for K in ks:
        d = S.KagomeSU2((A[0], A[1]), (A[2], A[3]), K=K, Stot=St, part=P).dim
        jobs.append((d, St, K))
jobs.sort(reverse=True)                          # largest first
free = list(range(ngpu)); running = {}; res = []; t0 = time.time()
pat = re.compile(r'lowest levels S = (\d+) .*?\[\s*([-0-9.eE]+)')
while jobs or running:
    while jobs and free:
        d, St, K = jobs.pop(0); g = free.pop(0)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable, '-u', os.path.join(HERE, 'run_gpu.py'), 'energy', *map(str, A), str(St), '1', str(K)]
        running[subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)] = (g, d, St, K, time.time())
    time.sleep(2)
    for p in [p for p in running if p.poll() is not None]:
        g, d, St, K, ts = running.pop(p); free.append(g)
        out = p.stdout.read(); m = pat.search(out)
        E = float(m.group(2)) if m else float('nan')
        res.append(dict(S=St, K=list(P.ks[K]), dim=d, E=E, seconds=time.time() - ts, gpu=g, ok=p.returncode == 0 and m is not None))
        print(f'   S = {St}, K = {np.round(P.ks[K], 4)}: dim {d:,}, E = {E:.12f}, {time.time() - ts:.0f} s on card {g}' + ('' if res[-1]['ok'] else '  FAILED\n' + out[-1500:]), flush=True)
wall = time.time() - t0
e0 = min(r['E'] for r in res if r['S'] == 0) if 0 in spins else float('nan')
e1 = min(r['E'] for r in res if r['S'] == 1) if 1 in spins else float('nan')
busy = sum(r['seconds'] for r in res)
print(f'kagome {name}: {len(res)} sectors on {ngpu} cards, wall {wall:.0f} s, card-busy sum {busy:.0f} s (balance {busy / (ngpu * wall):.2f}); '
      f'E0 {e0:.12f}, triplet {e1:.12f}, gap {e1 - e0:.9f}', flush=True)
print('JSON ' + json.dumps(dict(name=name, ngpu=ngpu, wall=wall, busy=busy, gap=e1 - e0, levels=res)), flush=True)
