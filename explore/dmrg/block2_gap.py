#!/usr/bin/env python3
"""Independent check of the gap with block2 (SU(2) multiplets, ordinary two-site DMRG): lowest S = 0 and S = 1 level of
a bond list written as JSON {"N": .., "bonds": [[i, j, J], ..]} (sites numbered layer by layer).  Runs in the
environment that has block2 (not the project environment: two OpenMP runtimes in one process crash).

Usage: block2_gap.py bonds.json D1,D2,.. [threads]"""
import sys, os, json, time, tempfile
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

spec = json.load(open(sys.argv[1])); N = spec['N']; Ds = [int(v) for v in sys.argv[2].split(',')]; th = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for D in Ds:
    E = {}
    for twos in (0, 2):
        t0 = time.perf_counter(); drv = DMRGDriver(scratch=tempfile.mkdtemp(prefix='b2-'), symm_type=SymmetryTypes.SU2, n_threads=th)
        drv.initialize_system(n_sites=N, heis_twos=1, spin=twos); b = drv.expr_builder()
        for i, j, J in spec['bonds']:
            b.add_term('(T+T)0', [min(i, j), max(i, j)], -np.sqrt(3)/2*J)
        mpo = drv.get_mpo(b.finalize(adjust_order=False), iprint=0); ket = drv.get_random_mps(tag=f'KET{twos}', bond_dim=min(D, 100), nroots=1); sw = 14
        E[twos] = drv.dmrg(mpo, ket, n_sweeps=sw, bond_dims=[min(D, 100)]*2 + [min(D, 400)]*2 + [D]*(sw-4), noises=[1e-4]*4 + [1e-5]*4 + [0]*(sw-8),
                           thrds=[1e-7]*sw, cutoff=0, iprint=0)
        print(f'block2 SU(2) N={N} S={twos//2} multiplets={D}: E = {E[twos]:.10f} | {time.perf_counter()-t0:.1f} s ({th} threads)', flush=True)
    print(f'  gap at {D} multiplets: {E[2]-E[0]:.8f}', flush=True)
