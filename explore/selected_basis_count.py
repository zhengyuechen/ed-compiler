#!/usr/bin/env python3
"""Could a part of the basis carry the ground state?  (LOG section 76, "rows" element; count before any code)
Selected-basis methods (the workhorse of quantum chemistry) keep only the basis states with large amplitudes and so cut
memory and time together, at the price of exactness.  This is the best case for any such scheme on a spin model: the
exact ground state of a symmetry block is computed, its basis states (orbit representatives of the S_z basis) are ranked
by their exact weight, and for the best f = 1 %, 3 %, 10 %, 30 % of them the script prints
  weight  : the part of the norm they carry
  dE      : lowest level of H restricted to them minus the exact level (variational)
Usage: selected_basis_count.py <kind> <a1x,a1y,a2x,a2y> <nup> [kx,ky irrep flip] [delta]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.sparse.linalg as sla
import edc_lattices as L, edc_sub, edc_cli
from edc_hubbard_sym import ground_state_vector

kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; nup = int(sys.argv[3])
k = tuple(float(v)*np.pi for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else (0.0, 0.0)
ir = sys.argv[5] if len(sys.argv) > 5 else 'X0'; flip = int(sys.argv[6]) if len(sys.argv) > 6 else 0
delta = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
spec = edc_cli.parse(f"lattice {kind} a1={a[0]},{a[1]} a2={a[2]},{a[3]}\ncouplings J1=1 Delta={delta}\nsector Sz=0\nsolve device=cpu\n")
_, cl = edc_cli.cluster(spec); m = edc_cli.spin_model(spec, kind, cl)
e = edc_sub.SubEngine(m, nup, cl, k, ir, flip, device='cpu', stored=True)
n = int(e.dim); dt = np.float64 if e.real else np.complex128
E0, it, _ = e.ground_energy(tol=1e-13, etol=1e-13); psi, Er, res = ground_state_vector(e); psi = np.asarray(psi)
w = np.abs(psi)**2; order = np.argsort(-w); cum = np.cumsum(w[order])
out = dict(lattice=kind, N=cl.N, nup=nup, dim=n, E0=float(Er), residual=float(res), participation=float(1.0/np.sum(w*w)/n), rows=[])
x = np.zeros(n, dt); y = np.zeros(n, dt)
for f in (0.01, 0.03, 0.1, 0.3):
    keep = order[:max(2, int(f*n))]; nk = len(keep)

    def mv(v):
        x[:] = 0; x[keep] = v; e.matvec(x, y); return y[keep].copy()
    v0 = psi[keep].astype(dt); v0 /= np.linalg.norm(v0)
    val = sla.eigsh(sla.LinearOperator((nk, nk), matvec=mv, dtype=dt), k=1, which='SA', v0=v0, tol=1e-9)[0][0]
    out['rows'].append(dict(fraction=f, states=nk, weight=float(cum[nk-1]), dE=float(val-Er)))
print(json.dumps(out))
