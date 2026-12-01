#!/usr/bin/env python3
"""Exploratory (assistant, 2026-11-20): per-bond-update log of two-site DMRG on mainstream chains, to bound
what any policy that skips bond updates could save.  Usage: bond_oracle.py <heis1|hubbard|rfheis> <chi> [L]"""
import sys, json, time
import numpy as np
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg
MODEL, CHI = sys.argv[1], int(sys.argv[2]); L = int(sys.argv[3]) if len(sys.argv) > 3 else 100
if MODEL == 'heis1':
    from tenpy.models.spins import SpinChain
    m = SpinChain(dict(L=L, S=1.0, Jx=1., Jy=1., Jz=1., bc_MPS='finite', conserve='Sz'))
elif MODEL == 'rfheis':   # spin-1/2 Heisenberg chain in a random field, the standard disordered chain
    from tenpy.models.spins import SpinChain
    hz = np.random.default_rng(7).uniform(-3., 3., L)
    m = SpinChain(dict(L=L, S=0.5, Jx=1., Jy=1., Jz=1., hz=hz, bc_MPS='finite', conserve='Sz'))
else:
    from tenpy.models.hubbard import FermiHubbardChain
    m = FermiHubbardChain(dict(L=L, t=1., U=8., mu=0., bc_MPS='finite', cons_N='N', cons_Sz='Sz'))
psi = MPS.from_product_state(m.lat.mps_sites(), ['up', 'down']*(L//2), bc='finite')
NS = 14
eng = dmrg.TwoSiteDMRGEngine(psi, m, dict(mixer=True, mixer_params=dict(amplitude=1e-4, decay=2., disable_after=4),
        chi_list={0: max(CHI//8, 16), 1: max(CHI//4, 16), 2: max(CHI//2, 16), 3: CHI},
        trunc_params=dict(svd_min=1e-10), max_sweeps=NS, min_sweeps=NS, max_E_err=1e-16, max_S_err=1e-16, combine=True))
t0 = time.time(); E, _ = eng.run(); wall = time.time()-t0
us = eng.update_stats
out = dict(model=MODEL, chi=CHI, L=L, wall=wall, E=float(E), keys=list(us.keys()),
           i0=[int(x) for x in us['i0']], E_total=[float(x) for x in us['E_total']],
           N_lanczos=[int(x) for x in us['N_lanczos']], time=[float(x) for x in us['time']],
           ov_change=[float(x) for x in us['ov_change']], err=[float(getattr(x, 'eps', 0.0)) for x in us['err']],
           sweep_E=[float(x) for x in eng.sweep_stats['E']], sweep_time=[float(x) for x in eng.sweep_stats['time']])
print(json.dumps(out))
