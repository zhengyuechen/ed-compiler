#!/usr/bin/env python3
"""Single-precision vectors, double-precision energy?  (LOG section 76, bytes per component)
Lanczos with single-precision vectors gives the lowest Ritz value to about 1e-7 |E|.  The Ritz vector itself is good to
about 1e-7 as well, and the energy error of a vector is second order in its error: the Rayleigh quotient
<x|H|x> / <x|x> of the single-precision Ritz vector, accumulated in double precision, should be good to about
r^2 / gap with r the residual of that vector.  Printed for a few blocks: error of the Ritz value, of the Rayleigh
quotient, and the residual, against the double-precision run.
Usage: fp32_rayleigh.py [nup ...]"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattices as L, edc_hubbard_sym as hs, edc_sub

cl = L.LatticeCluster('kagome', (3, 0), (0, 3)); model = cl.heisenberg(1.0)
for nup in [int(v) for v in sys.argv[1:]] or [14, 17, 19]:
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, cl.N-nup)[:8:3]:
        e64 = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='cpu', point_ops=pops, stored=True)
        E64, it64, _ = e64.ground_energy(tol=1e-13, etol=1e-13)
        e32 = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='cpu', point_ops=pops, stored=True, precision='fp32')
        E32, it32, _ = e32.ground_energy(tol=1e-9)
        psi, Er, res = hs.ground_state_vector(e32)                       # single-precision Ritz vector (replay)
        x32 = np.asarray(psi).astype(np.float32 if e32.real else np.complex64)
        y32 = np.zeros_like(x32); e32.matvec(x32, y32)                    # product in single-precision storage, double sums per row
        xd = x32.astype(np.float64 if e32.real else np.complex128); yd = y32.astype(xd.dtype)
        rq = float(np.real(np.vdot(xd, yd))/np.real(np.vdot(xd, xd)))
        y64 = np.zeros_like(xd); e64.matvec(xd, y64)                      # the same quotient with a double-precision product
        rq64 = float(np.real(np.vdot(xd, y64))/np.real(np.vdot(xd, xd)))
        r = float(np.linalg.norm(y64-rq64*xd)/np.linalg.norm(xd))
        print(f'nup {nup} {ir} dim {e64.dim:7d} E64 {float(E64):.10f} ({it64} steps) | fp32: {it32} steps, Ritz value off {float(E32)-float(E64):+.1e}, '
              f'Rayleigh quotient off {rq-float(E64):+.1e} (double product: {rq64-float(E64):+.1e}), residual {r:.1e}', flush=True)
