#!/usr/bin/env python3
"""Does the storage precision of the Lanczos vectors change the thermodynamics of an FTLM run?  (LOG section 76)
Reads the per-block records of bench/ftlm.py (alphas, betas of R chains per block; the runs share their start vectors) and
prints energy and specific heat per site of the M sector at a list of temperatures, and the largest difference to the
first file.  The Lanczos coefficients themselves separate after some tens of steps in any precision (the recurrence is
unstable); what matters is the estimator
    Z(T) = sum_blocks mult * dim / R * sum_r sum_j |q_1j|^2 exp(-eps_j / T).
Usage: ftlm_precision.py N reference.jsonl other.jsonl [...]"""
import sys, json
import numpy as np
from scipy.linalg import eigh_tridiagonal

N = int(sys.argv[1]); T = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0])


def thermo(path):
    eps, wts = [], []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line); A = np.array(r['alphas']); B = np.array(r['betas'])
        for a, b in zip(A, B):
            m = len(a); e, q = eigh_tridiagonal(a, b[:m-1] if len(b) >= m-1 else b)
            eps.append(e); wts.append(r['mult']*r['dim']/r['R']*q[0]**2)
    eps, wts = np.concatenate(eps), np.concatenate(wts); e0 = eps.min(); out = []
    for t in T:
        w = wts*np.exp(-(eps-e0)/t); Z = w.sum(); E = (w*eps).sum()/Z; E2 = (w*eps**2).sum()/Z
        out.append((E/N, (E2-E*E)/t**2/N, np.log(Z)/N))
    return e0, np.array(out)


ref = thermo(sys.argv[2]); print('T            ', ' '.join(f'{t:9.2f}' for t in T))
print(f'{sys.argv[2].split("/")[-1][:28]:28s} lowest Ritz value {ref[0]:.8f}')
print('  E/N        ', ' '.join(f'{x:9.5f}' for x in ref[1][:, 0])); print('  C/N        ', ' '.join(f'{x:9.5f}' for x in ref[1][:, 1]))
for p in sys.argv[3:]:
    o = thermo(p); print(f'{p.split("/")[-1][:28]:28s} lowest Ritz value {o[0]:.8f}  (difference {o[0]-ref[0]:+.1e})')
    print('  dE/N       ', ' '.join(f'{x:9.1e}' for x in o[1][:, 0]-ref[1][:, 0])); print('  dC/N       ', ' '.join(f'{x:9.1e}' for x in o[1][:, 1]-ref[1][:, 1]))
