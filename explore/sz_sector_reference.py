#!/usr/bin/env python3
"""Reference: lowest energies of the square-lattice Heisenberg model on an Lx x Ly torus in the S_z = 0, K = (0,0), A1
sectors (spin flip +1 and -1) with the project's sublattice engine.  Usage: sz_sector_reference.py Lx Ly"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import edc_lattice as el, edc_sub
Lx, Ly = int(sys.argv[1]), int(sys.argv[2])
cl = el.Cluster((Lx, 0), (0, Ly)); model = cl.j1j2(1.0)
out = dict(Lx=Lx, Ly=Ly, N=cl.N, point_ops=cl.point_ops())
for flip in (1, -1):
    t0 = time.time()
    e = edc_sub.SubEngine(model, cl.N//2, cl, (0.0, 0.0), 'A1', flip, device='cpu')
    r = e.ground_energy(tol=1e-12, nev=2)
    out[f'flip{flip:+d}'] = dict(dim=int(e.dim), result=r if isinstance(r, (int, float)) else [float(x) if isinstance(x, (int, float)) else str(x) for x in (r if isinstance(r, (list, tuple)) else [r])],
                                 seconds=time.time()-t0)
print(json.dumps(out, default=str))
