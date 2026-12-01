#!/usr/bin/env python3
"""Reference excitations from the existing package (TeNPy) on the infinite kagome cylinder:
plane-wave (quasiparticle) excitations with S_z = +1 on a ground state stored by tenpy_yc8_gs.py.

    tenpy_exc.py state.pkl out.json P1:P2:... [nev=2] [nmax=80]

P = momentum per MPS unit cell in units of pi.  The MPS unit cell of the package is the translation by Lx lattice
vectors a1; a1 = one ring along the axis AND one spin (half a cell) around, so for Lx = 2 the cell translation is
"two rings along" times "one cell around".  A level of the layer engine with momentum 2 pi K / c around and p per two
rings therefore appears in the package at  P = p + 2 pi K / c  (mod 2 pi); the package does not resolve K.
Only S_z is conserved: a level found here can have any total spin >= 1."""
import sys, json, time, pickle, resource
import numpy as np
import tenpy
from tenpy.models.spins import SpinModel
from tenpy.networks.uniform_mps import UniformMPS
from tenpy.algorithms.plane_wave_excitation import PlaneWaveExcitationEngine

pkl, out = sys.argv[1], sys.argv[2]; Ps = [float(x) for x in sys.argv[3].replace(':', ',').split(',')]; opt = dict(a.split('=', 1) for a in sys.argv[4:]); nev = int(opt.get('nev', 2)); nmax = int(opt.get('nmax', 80))
d = pickle.load(open(pkl, 'rb')); psi = d['psi']; M = SpinModel(d['model_params']); L = psi.L; t0 = time.time()
upsi = UniformMPS.from_MPS(psi); eng = PlaneWaveExcitationEngine(upsi, M, dict(lanczos_params=dict(N_max=nmax, E_tol=1e-9, reortho=True), sum_method='GMRES')); tb = time.time()-t0
res = dict(package=f'tenpy {tenpy.__version__}', state=pkl, chi=d['chi'], E_per_spin=d['E'], sites_per_cell=L, seconds_setup=tb, levels=[])
print(f'{pkl}: chi {d["chi"]}, {L} spins per cell, uniform form and environments {tb:.0f} s', flush=True)
for P in Ps:
    t0 = time.time(); Es, _, N = eng.run(P*np.pi/L, qtotal_change=[2], num_ev=nev); dt = time.time()-t0; Es = sorted(float(np.real(e)) for e in np.atleast_1d(Es))
    res['levels'].append(dict(P_over_pi=P, E=Es, krylov=int(N), seconds=dt, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)); json.dump(res, open(out, 'w'), indent=1)
    print(f'  P = {P:.4f} pi, S_z = +1: ' + ', '.join(f'{e:.6f}' for e in Es) + f'   ({N} Krylov vectors, {dt:.0f} s)', flush=True)
