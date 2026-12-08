#!/usr/bin/env python3
"""Random-bond XXZ on a cluster without lattice symmetry (edc.lattice.clusters.NoSymmetry, bond_disorder;
bench/ftlm/thermo_run.py --disorder): on the 12-site triangular torus (2,2),(-2,4), alpha 0.595, sigma 0.3, two
realizations, SubEngine in the plain S^z basis (stored and on-the-fly products, both spin-flip parities at S^z = 0)
gives a symmetric matrix whose spectrum equals a dense Hamiltonian built independently from the bond list, sector by
sector (< 1e-12); the exact spectra satisfy ln W / N = ln 2 and Var_inf(H) = (1 + 2 alpha^2)/16 sum_b w_b^2 (< 1e-12);
the draws are the same for every sigma and their weights have mean 1, standard deviation sigma.
CPU, about half a minute."""
import os, sys, math, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import edc, edc.lattice.clusters as L, edc.ed.sub as edc_sub

alpha, sigma = 0.595, 0.3
cl = L.NoSymmetry('triangular', (2, 2), (-2, 4)); N = cl.N
assert N == 12 and len(cl.bonds(1)) == 36
# draws: independent of sigma, mean 1 and spread sigma
b1, u1, w1 = L.bond_disorder(cl, 0.1, 3); b2, u2, w2 = L.bond_disorder(cl, 0.3, 3)
assert b1 == b2 and np.array_equal(u1, u2) and np.allclose(w2 - 1, 3*(w1 - 1))
uu = np.concatenate([L.bond_disorder(cl, 1.0, r)[1] for r in range(400)])
assert abs(uu.mean()) < 0.02 and abs(math.sqrt(3)*uu.std() - 1) < 0.02


def dense_sector(bonds, w, nup):
    """H in the S^z basis of sector nup from the bond list alone."""
    states = [sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)]; pos = {s: k for k, s in enumerate(states)}
    H = np.zeros((len(states),)*2)
    for k, s in enumerate(states):
        for (i, j), wb in zip(bonds, w):
            si, sj = (s >> i) & 1, (s >> j) & 1
            H[k, k] += wb*(0.25 if si == sj else -0.25)
            if si != sj:
                H[pos[s ^ (1 << i) ^ (1 << j)], k] += 0.5*alpha*wb
    return H


worst = 0.0; allev = []
for draw in range(2):
    bonds, u, w = L.bond_disorder(cl, sigma, draw)
    model = edc.SpinHalfModel(N)
    for (i, j), wb in zip(bonds, w):
        model.zz(i, j, wb); model.exchange(i, j, alpha*wb)
    ev_all = []
    for nup in range(N + 1):
        ref = np.linalg.eigvalsh(dense_sector(bonds, w, nup))
        if 2*nup < N:
            ev_all.append(ref); continue                              # sectors below half filling: mirror images
        got = []
        for flip in ((1, -1) if 2*nup == N else (0,)):
            for stored in (False, True):
                e = edc_sub.SubEngine(model, nup, cl, (0.0, 0.0), 'A', flip, device='cpu', stored=stored)
                n = e.dim; Hm = np.zeros((n, n)); x = np.zeros(n); y = np.zeros(n)
                for c in range(n):
                    x[c] = 1.0; y[:] = 0.0; e.matvec(x, y, accumulate=True); Hm[:, c] = y; x[c] = 0.0
                assert np.abs(Hm - Hm.T).max() < 1e-13
                ev = np.linalg.eigvalsh(Hm)
                if stored:
                    assert np.abs(ev - prev).max() < 1e-12
                prev = ev
            got.append(prev)
        got = np.sort(np.concatenate(got)); assert len(got) == len(ref), (draw, nup)
        worst = max(worst, float(np.abs(got - ref).max()))
        ev_all.append(got)
    ev = np.concatenate(ev_all); assert len(ev) == 2**N
    lnW = math.log(len(ev))/N
    var = float(np.mean(ev**2) - np.mean(ev)**2); var_ref = (1 + 2*alpha**2)/16*float(np.sum(w**2))
    assert abs(lnW - math.log(2)) < 1e-12 and abs(var - var_ref) < 1e-12*var_ref, (lnW, var, var_ref)
    allev.append(ev)
assert worst < 1e-12, worst
print(f'disorder (sigma {sigma}, two draws, 12 sites): SubEngine without symmetry vs dense from the bond list {worst:.1e}; '
      f'sum rules ln W/N = ln 2, Var(H) = (1+2a^2)/16 sum w^2 to 1e-12')
print('test_thermo_disorder: ok')
