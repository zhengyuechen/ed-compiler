#!/usr/bin/env python3
"""Lowest state of every (S_z, K) sector of a kagome YC cylinder with the frozen GPU back end v3 (tag dmrg-gpu-v3, class DMRGGPU3), with
its two profiles along the cylinder: <S_z> of every layer and the energy steps (profiles.py; checked against exact
diagonalisation there).  Production runs import the engine only from the frozen copy.
Usage: v3_profile.py V3_DIR Lx c D seeds out.json [tail] [sz=0,1,2,3]"""
import sys, os, json, time
V1 = sys.argv[1]; sys.path.insert(0, V1); sys.path.insert(0, os.path.join(V1, 'bench', 'dmrg_gpu'))
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_gpu as eg, edc_dmrg_gpu3 as e3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profiles import profiles
Lx, c, D = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); seeds = [int(s) for s in sys.argv[5].split(',')]; out = sys.argv[6]
tail = 'tail' in sys.argv; szs = next((list(map(int, a[3:].split(','))) for a in sys.argv if a.startswith('sz=')), [0, 1])
lat = ed.kagome_cylinder(Lx, c, tail=tail); model = ed.Model(lat); N = lat.N
res = dict(lattice=lat.name, N=N, D=D, version='dmrg-gpu-v3 887a3fc', layer_sizes=[len(y) for y in lat.layers], runs=[]); pool = cp.get_default_memory_pool()
for seed in seeds:
    for sz in szs:
        for K in range(c//2+1):
            nup = N//2 + sz; t0 = time.perf_counter()
            E, eng, rows = eg.run(model, D, nup=nup, K=K, cls=e3.DMRGGPU3, seed=seed, log=lambda *a: None)
            t1 = time.perf_counter(); pr = profiles(eng, D, nup, E); t2 = time.perf_counter()
            r = dict(seed=seed, Sz=sz, K=K, E=float(E), seconds=t1-t0, profile_seconds=t2-t1, pool_gib=float(rows[-1].get('peak_pool_GiB', pool.total_bytes()/2**30)),
                     sweep_E=[float(x.get('E', np.nan)) for x in rows], **pr)
            res['runs'].append(r); json.dump(res, open(out, 'w'), indent=1)
            print(f'seed {seed} S_z {sz} K {K}: E = {E:.10f}, {t1-t0:.0f} s + {t2-t1:.0f} s, pool {r["pool_gib"]:.1f} GiB, steps sum - E = {sum(pr["energy_steps"])-E:+.1e}\n   layer S_z: '
                  + ' '.join(f'{x:+.3f}' for x in pr['layer_sz']) + '\n   energy steps: ' + ' '.join(f'{x:+.5f}' for x in pr['energy_steps']), flush=True)
            del eng; pool.free_all_blocks()
