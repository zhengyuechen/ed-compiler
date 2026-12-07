#!/usr/bin/env python3
"""Kagome YC cylinders: the layer DMRG of edc.dmrg.layer.py against block2 on the same bond list.

Usage: kagome_bench.py ours   Lx c D1,D2,.. [Delta] [nup] [K1,K2,..]      (project environment)
       kagome_bench.py block2 Lx c D1,D2,.. [Delta] [nup] [su2]           (environment with block2)
Sites are numbered layer by layer (ring, then the layer of single spins, then the next ring); block2 runs its
two-site DMRG along that order."""
import sys, os, time, tempfile
import numpy as np


def cell_bonds(Lx, c):
    """The cylinder from its unit cell, numbered ring by ring (as edc.dmrg.layer.kagome_cylinder_cells; copied here because
    the block2 process must not load the OpenMP runtime that edc.py loads: two runtimes in one process crash)."""
    s0 = lambda i, j: 3*c*j + 2*(i % c); s1 = lambda i, j: 3*c*j + 2*(i % c) + 1; s2 = lambda i, j: 3*c*j + 2*c + (i % c); b = []
    for j in range(Lx):
        for i in range(c):
            b += [(s0(i, j), s1(i, j)), (s1(i, j), s0(i+1, j))]
            if j+1 < Lx:
                b += [(s0(i, j), s2(i, j)), (s1(i, j), s2(i, j)), (s2(i, j), s0(i, j+1)), (s2(i, j), s1(i-1, j+1))]
    return [(min(a, d), max(a, d), 1.0) for a, d in b]


who, Lx, c = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); Ds = [int(v) for v in sys.argv[4].split(',')]
Delta = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
N = c*(3*Lx-1); name = f'kagome cylinder YC{2*c}, {Lx} rings'; nup = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] != '-' else N//2
if who == 'ours':
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    import edc.dmrg.layer as ed
    lat = ed.kagome_cylinder(Lx, c)
    Ks = [int(v) for v in sys.argv[7].split(',')] if len(sys.argv) > 7 else list(range(c)); model = ed.Model(lat, Delta=Delta)
    for D in Ds:
        for K in Ks:
            E, eng, info = ed.ground_state(model, D, nup=nup, K=K)
            print(f'ours   {lat.name} N={N} nup={nup} Delta={Delta} K={K} D={D}: E = {E:.8f} | {info["time"]:.1f} s (products {info["t_products"]:.1f}, '
                  f'SVD {info["t_svd"]:.1f}, env {info["t_env"]:.1f}) | products {info["products"]} | discarded {info["discarded"]:.1e} | '
                  f'dense {info["dense_multiply_adds"]:.2e}', flush=True)
else:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    su2 = len(sys.argv) > 7 and sys.argv[7] == 'su2'; bonds = cell_bonds(Lx, c)
    for D in Ds:
        t0 = time.perf_counter()
        drv = DMRGDriver(scratch=tempfile.mkdtemp(prefix='b2-', dir=os.environ.get('BLOCK2_SCRATCH')), symm_type=SymmetryTypes.SU2 if su2 else SymmetryTypes.SGB,
                         n_threads=int(os.environ.get('BLOCK2_THREADS', 4)))
        if su2:
            assert Delta == 1.0; drv.initialize_system(n_sites=N, heis_twos=1, spin=abs(2*nup-N))
        else:
            drv.initialize_system(n_sites=N, heis_twos=1, heis_twosz=2*nup-N)
        b = drv.expr_builder()
        for i, j, J in bonds:
            if su2:
                b.add_term('(T+T)0', [i, j], -np.sqrt(3)/2*J)
            else:
                b.add_term('PM', [i, j], 0.5*J); b.add_term('MP', [i, j], 0.5*J); b.add_term('ZZ', [i, j], J*Delta)
        mpo = drv.get_mpo(b.finalize(adjust_order=not su2), iprint=0); ket = drv.get_random_mps(tag='KET', bond_dim=min(D, 100), nroots=1)
        sw = 12; E = drv.dmrg(mpo, ket, n_sweeps=sw, bond_dims=[min(D, 100)]*2 + [min(D, 400)]*2 + [D]*(sw-4), noises=[1e-4]*4 + [1e-5]*4 + [0]*(sw-8),
                              thrds=[1e-6]*sw, cutoff=0, iprint=0)
        print(f'block2 {"SU(2)" if su2 else "S_z  "} {name} N={N} nup={nup} Delta={Delta} D={D}: E = {E:.8f} | {time.perf_counter()-t0:.1f} s', flush=True)
