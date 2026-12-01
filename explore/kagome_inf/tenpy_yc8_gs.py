#!/usr/bin/env python3
"""Reference point from an existing package (TeNPy) for the infinite kagome cylinder YC8 with zero twist:
the singlet ground state by infinite DMRG, S_z conserved, no momentum blocks.

    tenpy_yc8_gs.py out_prefix chi1:chi2:... [Ly=4] [Lx=2] [seed=0]

Geometry: tenpy.models.lattice.Kagome, periodic along the lattice vector a2 (Ly unit cells, circumference 2 Ly spins:
YC(2 Ly)), infinite along a1, no shift of the boundary (zero twist); MPS unit cell Lx = 2 rings = 24 spins for YC8, the
unit cell of the layer engine.  Nearest-neighbour Heisenberg, J = 1.

For every bond dimension in the list (each stage continues the previous state): energy per spin (from the MPO), the
truncation error and entanglement entropies, <S_z> of every spin, the correlation length, and <S_i.S_j> of each of the
48 bonds of the unit cell with the positions of its two spins (the classes of bonds are assigned in the comparison
script from the positions), wall time and peak memory.  One JSON per stage, out_prefix_chi<chi>.json, and the state as
out_prefix_chi<chi>.pkl (pickle) for the excitation runs."""
import sys, time, json, resource
import numpy as np
import tenpy
from tenpy.models.spins import SpinModel
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg

out = sys.argv[1]; chis = [int(x) for x in sys.argv[2].replace(':', ',').split(',')]; opt = dict(a.split('=', 1) for a in sys.argv[3:]); Ly = int(opt.get('Ly', 4)); Lx = int(opt.get('Lx', 2)); seed = int(opt.get('seed', 0))
M = SpinModel(dict(lattice='Kagome', Lx=Lx, Ly=Ly, bc_y='cylinder', bc_MPS='infinite', S=0.5, Jx=1.0, Jy=1.0, Jz=1.0, conserve='Sz'))
lat = M.lat; N = lat.N_sites; rng = np.random.default_rng(seed); state = ['up', 'down']*(N//2)
if seed:
    state = list(rng.permutation(state))
psi = MPS.from_product_state(lat.mps_sites(), state, bc='infinite'); a1, a2 = lat.basis[0], lat.basis[1]; circ = Ly*a2; chat = a2/np.linalg.norm(a2); xhat = np.array([chat[1], -chat[0]])
if xhat @ a1 < 0:
    xhat = -xhat
print(f'tenpy {tenpy.__version__}; kagome Lx = {Lx}, Ly = {Ly}: {N} spins per MPS unit cell; basis a1 = {a1}, a2 = {a2}; circumference along a2, length {np.linalg.norm(circ):.4f}', flush=True)
pairs = []
for u1, u2, dx in lat.pairs['nearest_neighbors']:
    mi, mj, _, _ = lat.possible_couplings(u1, u2, dx)
    pairs += [(int(i), int(j)) for i, j in zip(mi, mj)]
print(f'{len(pairs)} bonds per unit cell', flush=True)


def position(i):
    return lat.position(lat.mps2lat_idx(i))


for stage, chi in enumerate(chis):
    t0 = time.time()
    par = dict(mixer=True, mixer_params=dict(amplitude=1e-4, decay=1.5, disable_after=12), trunc_params=dict(chi_max=chi, svd_min=1e-10), max_E_err=1e-8, max_S_err=1e-5,
               max_sweeps=60, min_sweeps=6 if stage else 12, N_sweeps_check=2)
    if stage == 0:
        par['chi_list'] = {0: min(chi, 32), 3: min(chi, 64), 6: chi}
    eng = dmrg.TwoSiteDMRGEngine(psi, M, par); E, psi = eng.run(); t1 = time.time()
    Emp = float(np.real(M.H_MPO.expectation_value(psi))); S = [float(x) for x in psi.entanglement_entropy()]; sz = [float(np.real(x)) for x in psi.expectation_value('Sz')]
    try:
        xi = float(psi.correlation_length())                      # in units of MPS unit cells along the axis
    except Exception as e:                                             # noqa: correlation length is extra information
        xi = None
    bonds = []
    for i, j in pairs:
        i, j = min(i, j), max(i, j)
        e = psi.expectation_value_term([('Sz', i), ('Sz', j)]) + 0.5*(psi.expectation_value_term([('Sp', i), ('Sm', j)]) + psi.expectation_value_term([('Sm', i), ('Sp', j)]))
        pi, pj = position(i), position(j); d = pj-pi; d = min((d+n*circ for n in (-1, 0, 1)), key=np.linalg.norm)
        bonds.append(dict(i=i, j=j, E=float(np.real(e)), x=float(pi @ xhat), y=float(pi @ chat), dx=float(d @ xhat), dy=float(d @ chat)))
    st = eng.sweep_stats; res = dict(package=f'tenpy {tenpy.__version__}', Lx=Lx, Ly=Ly, N=N, chi=chi, chi_reached=int(max(psi.chi)), E_per_spin=Emp, E_dmrg=float(np.real(E)), sweeps=int(len(st['E'])),
                                     E_history=[float(np.real(x)) for x in st['E']], trunc_err=[float(x) for x in st['max_trunc_err']], S_max=max(S), S=S, Sz=sz, correlation_length=xi,
                                     bonds=bonds, bond_sum_per_spin=float(sum(b['E'] for b in bonds)/N), seconds=t1-t0, seconds_measure=time.time()-t1, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                                     circumference=float(np.linalg.norm(circ)), a1=[float(a1 @ xhat), float(a1 @ chat)])
    json.dump(res, open(f'{out}_chi{chi}.json', 'w'), indent=1)
    import pickle
    with open(f'{out}_chi{chi}.pkl', 'wb') as f:                       # the state, for the excitation runs (no h5py in this environment)
        pickle.dump(dict(psi=psi, chi=chi, E=Emp, model_params=dict(lattice='Kagome', Lx=Lx, Ly=Ly, bc_y='cylinder', bc_MPS='infinite', S=0.5, Jx=1.0, Jy=1.0, Jz=1.0, conserve='Sz')), f)
    es = np.array([b['E'] for b in bonds])
    print(f'chi {chi} (reached {res["chi_reached"]}): E per spin {Emp:.8f} (sum of bonds / N {res["bond_sum_per_spin"]:.8f}), {res["sweeps"]} sweeps, last truncation error {res["trunc_err"][-1]:.1e}, '
          f'S_max {res["S_max"]:.4f}, xi {xi}, max |S_z| {max(abs(x) for x in sz):.1e}, bond energies {es.min():.5f} ... {es.max():.5f}, {t1-t0:.0f} s, peak memory {res["peak_rss_gb"]:.1f} GB', flush=True)
