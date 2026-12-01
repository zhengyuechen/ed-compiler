#!/usr/bin/env python3
"""block2 with SU(2) multiplets on a kagome cylinder: energy and wall time per sweep, for the comparison of (the frozen GPU back end v1 against block2 SU(2) at equal accuracy).  One state (spin S), one bond dimension per run,
fresh driver, the same schedule as explore/dmrg/block2_gap.py; every sweep's energy and elapsed time is recorded.
Usage: b2_su2_bench.py bonds.json M S threads out.json"""
import sys, os, json, time, tempfile
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

spec = json.load(open(sys.argv[1])); N = spec['N']; M = int(sys.argv[2]); S = int(sys.argv[3]); th = int(sys.argv[4]); out = sys.argv[5]
t0 = time.perf_counter()
drv = DMRGDriver(scratch=tempfile.mkdtemp(prefix='b2s-', dir=os.environ.get('B2_SCRATCH', '.')), symm_type=SymmetryTypes.SU2, n_threads=th, stack_mem=40 << 30)
drv.initialize_system(n_sites=N, heis_twos=1, spin=2*S); b = drv.expr_builder()
for i, j, J in spec['bonds']:
    b.add_term('(T+T)0', [min(i, j), max(i, j)], -np.sqrt(3)/2*J)
mpo = drv.get_mpo(b.finalize(adjust_order=False), iprint=0); ket = drv.get_random_mps(tag='KET', bond_dim=min(M, 100), nroots=1)
sw = 14; dims = [min(M, 100)]*2 + [min(M, 400)]*2 + [M]*(sw-4)
t_setup = time.perf_counter()-t0
E = drv.dmrg(mpo, ket, n_sweeps=sw, bond_dims=dims, noises=[1e-4]*4 + [1e-5]*4 + [0]*(sw-8), thrds=[1e-7]*8 + [1e-9]*(sw-8), cutoff=0, iprint=1)
t_end = time.perf_counter()-t0
res = dict(N=N, name=spec['name'], multiplets=M, S=S, threads=th, E=float(E), setup_seconds=t_setup, wall_seconds=t_end)
json.dump(res, open(out, 'w')); print(json.dumps(res), flush=True)
