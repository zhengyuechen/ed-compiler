#!/usr/bin/env python3
"""Two quick tests of 'drop an assumption' ideas (LOG section 60).
1. Is the ground state concentrated on few basis states?  Sorted weights |c|^2 of the exact ground state in the S_z orbit
   basis and in the ring-of-rows basis: how many basis states carry 99 %, 99.99 %, 99.9999 % of the weight.
2. Do single-precision vectors give double-precision energies?  The Rayleigh quotient is second order in the error of the
   vector: take the single-precision Lanczos ground state and evaluate <v|H|v>/<v|v> in double precision.
Usage: creative_tests.py Lx Ly"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, edc_lattice as el, edc_sub, edc_rows
from edc_hubbard_sym import ground_state_vector
Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); cl = el.Cluster((Lx, 0), (0, Ly)); flip = 1 if (cl.N//2) % 2 == 0 else -1
def conc(w):
    w = np.sort(w)[::-1]; c = np.cumsum(w)/w.sum()
    return {f'{p}': int(np.searchsorted(c, p)+1) for p in (0.99, 0.9999, 0.999999)}
e = edc_sub.SubEngine(cl.j1j2(1.0), cl.N//2, cl, (0.0, 0.0), 'A1', flip, device='cpu')
E64 = float(e.ground_energy(tol=1e-13)[0]); psi = np.asarray(ground_state_vector(e)[0], dtype=np.float64)
out = dict(torus=f'{Lx}x{Ly}', sz_dim=int(e.dim), sz_E=E64, sz_states_for_weight=conc(psi**2))
r = edc_rows.RowsEngine(Lx, Ly); rp, ci, va = r._host; C = sp.csr_matrix((va, ci, rp), shape=(r.dim, r.dim))
ev, vec = sla.eigs(C, k=1, which='SR', tol=1e-12); c = vec[:, 0].real
out.update(rows_dim=int(r.dim), rows_E=float(ev[0].real), rows_states_for_weight=conc(c**2))
if flip == 1:                                                    # test 2 only where the lowest state of the sector is the target
    e32 = edc_sub.SubEngine(cl.j1j2(1.0), cl.N//2, cl, (0.0, 0.0), 'A1', flip, device='cpu', precision='fp32')
    r32 = e32.ground_energy(tol=1e-7); v = np.asarray(ground_state_vector(e32)[0]).astype(np.float64); y = np.zeros(e.dim)
    e.matvec(v, y); Erq = float(np.dot(v, y)/np.dot(v, v))
    out.update(fp32_lanczos_E=float(r32[0]), fp32_lanczos_error=abs(float(r32[0])-E64), fp32_vector_error=float(np.linalg.norm(v/np.linalg.norm(v)-psi*np.sign(np.dot(v, psi)))),
               rayleigh_double_E=Erq, rayleigh_double_error=abs(Erq-E64), fp32_iterations=int(r32[1]))
print(json.dumps(out))
