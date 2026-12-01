#!/usr/bin/env python3
"""How few bytes per component can the two Lanczos vectors have?  A test on a real block.

Two-vector Lanczos in which the vectors live in a storage format and all sums are done in double precision on the
stored values, as a kernel with low-precision storage and double accumulation would do.  One step:
    u = H v - b v_prev      (double, row by row; the kernel also accumulates a = <v|u> from the unrounded rows)
    u -> stored             (rounding 1: u takes the memory of v_prev)
    u = u - a v, b = |u|    (double), u / b -> stored   (rounding 2)
Formats: FP64, FP32, FP16 (IEEE half, the vector scaled so that its entries are of order one), B16, B12 and B8 (blocks
of 64 entries that share one single-precision scale; a signed integer of 16, 12 or 8 bits per entry).
Reported against the converged double-precision level: the lowest Ritz value, and the Rayleigh quotient and residual
(both in double) of the Ritz vector rebuilt by a replay in the same storage format, the sum itself kept in double; and
the Rayleigh quotient when that sum is formed and kept in single precision.
Usage: storage_precision.py [steps]      (kagome 27 sites, N_up = 15, J2 = 0.05, k = 0, translations: 1,931,652 states)"""
import sys, os, time
import numpy as np
from scipy.linalg import eigh_tridiagonal
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_sub

cl = L.LatticeCluster('kagome', (3, 0), (0, 3)); m = cl.heisenberg(1.0, 0.05)
e = edc_sub.SubEngine(m, 15, cl, (0.0, 0.0), 'X0', 0, device='cpu', point_ops=['E']); D = e.dim; real = e.real
dt = np.float64 if real else np.complex128
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def blockq(x, bits):
    f = x.view(np.float64); n = len(f); pad = (-n) % 64; g = np.concatenate([f, np.zeros(pad)]).reshape(-1, 64)
    sc = np.abs(g).max(axis=1, keepdims=True).astype(np.float32).astype(np.float64)*(1+1e-6); sc[sc == 0] = 1.0; q = (1 << (bits-1))-1
    return (np.rint(g/sc*q)/q*sc).reshape(-1)[:n].view(x.dtype)


def half(x):
    s = np.sqrt(D)/np.linalg.norm(x)
    return ((x.view(np.float64)*s).astype(np.float16).astype(np.float64)/s).view(x.dtype)


FORMATS = {'FP64 (8 bytes)': lambda x: x,
           'FP32 (4 bytes)': lambda x: x.view(np.float64).astype(np.float32).astype(np.float64).view(x.dtype),
           'FP16 (2 bytes)': half,
           'B16 (2.06 bytes)': lambda x: blockq(x, 16),
           'B12 (1.56 bytes)': lambda x: blockq(x, 12),
           'B8 (1.06 bytes)': lambda x: blockq(x, 8)}


def run(store, coef=None):
    rng = np.random.default_rng(7); v = rng.standard_normal(D).astype(dt)
    if not real:
        v = v + 1j*rng.standard_normal(D)
    v = store(v/np.linalg.norm(v)); v /= np.linalg.norm(v); u = np.zeros(D, dt); A, B = [], []; psi = np.zeros(D, dt) if coef is not None else None
    psi4 = np.zeros(D, np.float32 if real else np.complex64) if coef is not None else None        # the same sum kept in single precision
    for it in range(steps if coef is None else len(coef)):
        if coef is not None:
            psi += coef[it]*v
            psi4 += (coef[it]*v).astype(psi4.dtype)
        e.matvec(v, u, accumulate=True); a = float(np.vdot(v, u).real); u = store(u); u -= a*v; b = float(np.linalg.norm(u)); A.append(a); B.append(b)
        w = store(u/b); w /= np.linalg.norm(w)                    # the norm of a stored vector is a scalar kept beside it
        v, u = w, -b*v
    return np.array(A), np.array(B), (psi, psi4)


Eref = e.ground_energy(tol=1e-13, rtol=1e-9)[0]
print(f'kagome 27, N_up 15, J2 = 0.05, k = 0, translations only: {D:,d} states, {"real" if real else "complex"}; {steps} steps; '
      f'double-precision level {Eref:.12f}')
for name, store in FORMATS.items():
    t0 = time.perf_counter(); A, B, _ = run(store); th, U = eigh_tridiagonal(A, B[:-1], select='i', select_range=(0, 1))
    _, _, (psi, psi4) = run(store, U[:, 0]); psi /= np.linalg.norm(psi); h = np.zeros(D, dt); e.matvec(psi, h); E = float(np.vdot(psi, h).real); res = float(np.linalg.norm(h-E*psi))
    p4 = psi4.astype(dt); p4 /= np.linalg.norm(p4); e.matvec(p4, h); E4 = float(np.vdot(p4, h).real)     # single-precision vector, sums in double
    print(f'  {name:18s} lowest Ritz value {th[0]:.10f} ({th[0]-Eref:+.1e}), gap to the next {th[1]-th[0]:.4f}; rebuilt vector: Rayleigh quotient '
          f'{E:.10f} ({E-Eref:+.1e}), residual {res:.1e}; the vector summed and kept in single precision: {E4-Eref:+.1e}; {time.perf_counter()-t0:.0f} s', flush=True)
