#!/usr/bin/env python3
"""What one effective-Hamiltonian product costs in ordinary (snake, S_z labels) DMRG, counted from a real state.

TeNPy finds the state at bond dimension D.  From the sizes of its S_z sectors on every bond, and the list of operator
strings that are open at every site (the same MPO as mps_ref.py), this counts the multiply-adds of a SINGLE-SITE
product at every site: for every open string and every block, (left sector) x (left sector) x (right sector) on the
left and the mirror image on the right.  Two-site DMRG, which the public codes run, costs twice that.
The sum over the L sites of one ring is what compares with one product of ring_dmrg.py on that ring.
Usage: snake_count.py Lx Ly D [J2]      (environment with TeNPy)"""
import sys
import numpy as np
from mps_ref import cylinder_bonds


def snake_state(Lx, Ly, D, J2=0.0, sweeps=12):
    from tenpy.networks.site import SpinHalfSite
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS
    from tenpy.algorithms import dmrg
    N = Lx*Ly; bonds = cylinder_bonds(Lx, Ly, J2=J2)
    site = SpinHalfSite(conserve='Sz'); lat = Chain(N, site, bc='open', bc_MPS='finite')

    class Model(CouplingModel, MPOModel):
        def __init__(self):
            CouplingModel.__init__(self, lat)
            for i, j, J in bonds:
                self.add_coupling_term(J, i, j, 'Sz', 'Sz'); self.add_coupling_term(0.5*J, i, j, 'Sp', 'Sm', plus_hc=True)
            MPOModel.__init__(self, lat, self.calc_H_MPO())
    M = Model(); psi = MPS.from_product_state(lat.mps_sites(), ['up', 'down']*(N//2), bc='finite')
    eng = dmrg.TwoSiteDMRGEngine(psi, M, {'mixer': True, 'max_sweeps': sweeps, 'min_sweeps': 4, 'max_E_err': 1e-10, 'max_trunc_err': None,
                                          'trunc_params': {'chi_max': D, 'svd_min': 1e-12}})
    E, psi = eng.run()
    dims = []                                                         # per bond: {number of up spins on the left: size}
    for i in range(N+1):
        leg = psi.get_B(min(i, N-1), form=None).get_leg('vL' if i < N else 'vR')
        d = {}
        for q, s in zip(np.asarray(leg.charges)[:, 0], leg.get_block_sizes()):
            m = (int(q)+i)//2; d[m] = d.get(m, 0) + int(s)
        dims.append(d)
    return float(E), dims, bonds


def product_cost(dims, bonds, N):
    out = {}
    for i, j, J in bonds:
        out.setdefault(min(i, j), []).append(max(i, j))
    opened = lambda i: [(s, c) for s in range(i+1) for c in range(3) if any(t > i for t in out.get(s, []))]
    shift = (0, 1, -1); cost = []
    for i in range(N):
        Dl, Dr = dims[i], dims[i+1]
        lw = [0] + [shift[c] for s, c in (opened(i-1) if i > 0 else [])]      # the finished part, then the open strings
        rw = [0] + [shift[c] for s, c in (opened(i) if i < N-1 else [])]
        f = 0
        for m, a in Dl.items():
            for s in (0, 1):
                b = Dr.get(m+s, 0)
                f += sum(Dl.get(m+d, 0) for d in lw)*a*b + sum(Dr.get(m+s+d, 0) for d in rw)*a*b
        cost.append(f)
    return cost


if __name__ == '__main__':
    Lx, Ly, D = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); J2 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    E, dims, bonds = snake_state(Lx, Ly, D, J2); N = Lx*Ly; cost = product_cost(dims, bonds, N)
    print(f'snake DMRG (TeNPy, S_z labels), cylinder of {Lx} rings x {Ly}' + (f', J2 = {J2}' if J2 else '') + f', D = {D}: E = {E:.10f}')
    for x in range(Lx):
        tot = [sum(dims[x*Ly+y].values()) for y in range(Ly+1)]
        print(f'  ring {x}: bond sizes along the ring {tot} | single-site product, summed over the ring: {sum(cost[x*Ly:(x+1)*Ly]):.3e} multiply-adds')
    print(f'  whole chain: {sum(cost):.3e} multiply-adds for one product at every site')
