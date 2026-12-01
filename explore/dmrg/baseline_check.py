#!/usr/bin/env python3
"""Public DMRG codes as the yardstick: TeNPy (two-site, S_z labels) and block2 (two-site,
S_z labels or SU(2) multiplets) on the same cylinders and the same bond list as mps_ref.py.

Usage: baseline_check.py Lx Ly D1,D2,... [exact] [tenpy|block2|block2su2|all] [J2] [threads]
Prints, for each code and bond dimension: energy, error against `exact` when given, wall time.
Run with the environment that has the two packages ."""
import sys, time, os, tempfile
import numpy as np
from mps_ref import cylinder_bonds


def run_tenpy(N, bonds, D, sweeps=10):
    from tenpy.networks.site import SpinHalfSite
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS
    from tenpy.algorithms import dmrg
    site = SpinHalfSite(conserve='Sz'); lat = Chain(N, site, bc='open', bc_MPS='finite')

    class Model(CouplingModel, MPOModel):
        def __init__(self):
            CouplingModel.__init__(self, lat)
            for i, j, J in bonds:
                self.add_coupling_term(J, i, j, 'Sz', 'Sz')
                self.add_coupling_term(0.5*J, i, j, 'Sp', 'Sm', plus_hc=True)
            MPOModel.__init__(self, lat, self.calc_H_MPO())
    M = Model()
    psi = MPS.from_product_state(lat.mps_sites(), ['up', 'down']*(N//2), bc='finite')
    eng = dmrg.TwoSiteDMRGEngine(psi, M, {'mixer': True, 'max_sweeps': sweeps, 'min_sweeps': 4, 'max_E_err': 1e-10, 'max_trunc_err': None,
                                          'trunc_params': {'chi_max': D, 'svd_min': 1e-12}})
    E, psi = eng.run()
    return float(E), dict(chi=max(psi.chi), mpo=max(M.H_MPO.chi), sweeps=eng.sweeps)


def run_block2(N, bonds, D, su2=False, sweeps=10, threads=4):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    scratch = tempfile.mkdtemp(prefix='block2-', dir=os.environ.get('BLOCK2_SCRATCH'))
    driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2 if su2 else SymmetryTypes.SGB, n_threads=threads)
    driver.initialize_system(n_sites=N, heis_twos=1, spin=0)
    b = driver.expr_builder()
    for i, j, J in bonds:
        if su2:
            b.add_term('(T+T)0', [i, j], -np.sqrt(3)/2*J)           # S_i.S_j; checked on the 4-site chain
        else:
            b.add_term('PM', [i, j], 0.5*J); b.add_term('MP', [i, j], 0.5*J); b.add_term('ZZ', [i, j], J)
    mpo = driver.get_mpo(b.finalize(adjust_order=not su2), iprint=0)
    ket = driver.get_random_mps(tag='KET', bond_dim=min(D, 100), nroots=1)
    dims = [min(D, 100)]*2 + [D]*(sweeps-2); noises = [1e-4]*4 + [1e-5]*2 + [0]*(sweeps-6)
    E = driver.dmrg(mpo, ket, n_sweeps=sweeps, bond_dims=dims, noises=noises, thrds=[float(os.environ.get('BLOCK2_THRDS', 1e-9))]*sweeps, cutoff=0, iprint=0)
    return float(E), dict(chi=ket.info.get_max_bond_dimension())


if __name__ == '__main__':
    Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); Ds = [int(v) for v in sys.argv[3].split(',')]
    exact = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != '-' else None
    which = sys.argv[5] if len(sys.argv) > 5 else 'all'; J2 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    threads = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    N = Lx*Ly; bonds = cylinder_bonds(Lx, Ly, J2=J2)
    codes = [c for c in ('tenpy', 'block2', 'block2su2') if which in ('all', c)]
    print(f'cylinder of {Lx} rings x {Ly}' + (f', J2 = {J2}' if J2 else '') + f': {N} sites, {len(bonds)} bonds')
    for code in codes:
        for D in Ds:
            t0 = time.perf_counter()
            if code == 'tenpy':
                E, info = run_tenpy(N, bonds, D)
            else:
                E, info = run_block2(N, bonds, D, su2=(code == 'block2su2'), threads=threads)
            dt = time.perf_counter()-t0
            print(f'{code:10s} D = {D:5d}: E = {E:.10f}' + (f' (error {E-exact:.1e})' if exact is not None else '') +
                  f' | {dt:.1f} s | {info}', flush=True)
