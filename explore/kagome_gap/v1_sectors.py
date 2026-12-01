#!/usr/bin/env python3
"""Lowest state of every (S_z, K) sector of a kagome YC cylinder with the frozen GPU back end v1 (tag dmrg-gpu-v1),
its energy per sweep and <S_z> of every layer.  Production runs import only from the frozen copy.
Usage: v1_sectors.py V1_DIR Lx c D seeds out.json [tail] [sz=0,1]"""
import sys, os, json, time
V1 = sys.argv[1]; sys.path.insert(0, V1); sys.path.insert(0, os.path.join(V1, 'bench', 'dmrg_gpu'))
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_gpu as eg
from example_v1 import layer_sz
Lx, c, D = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); seeds = [int(s) for s in sys.argv[5].split(',')]; out = sys.argv[6]
tail = 'tail' in sys.argv; szs = next((list(map(int, a[3:].split(','))) for a in sys.argv if a.startswith('sz=')), [0, 1])
lat = ed.kagome_cylinder(Lx, c, tail=tail); model = ed.Model(lat); N = lat.N
res = dict(lattice=lat.name, N=N, D=D, version='dmrg-gpu-v1 6bfa772', runs=[]); pool = cp.get_default_memory_pool()
for seed in seeds:
    for sz in szs:
        for K in range(c//2+1):
            nup = N//2 + sz; t0 = time.perf_counter()
            E, eng, rows = eg.run(model, D, nup=nup, K=K, cls=eg.DMRGGPU1b, seed=seed, log=lambda *a: None)
            t1 = time.perf_counter(); prof = layer_sz(eng, D, nup)
            r = dict(seed=seed, Sz=sz, K=K, E=float(E), seconds=t1-t0, pool_gib=float(rows[-1].get('peak_pool_GiB', pool.total_bytes()/2**30)),
                     sweep_E=[float(x.get('E', np.nan)) for x in rows], layer_sz=[float(x) for x in prof])
            res['runs'].append(r); json.dump(res, open(out, 'w'), indent=1)
            print(f'seed {seed} S_z {sz} K {K}: E = {E:.10f}, {t1-t0:.0f} s, pool {r["pool_gib"]:.1f} GiB | layer S_z: ' + ' '.join(f'{x:+.3f}' for x in prof), flush=True)
            del eng; pool.free_all_blocks()
