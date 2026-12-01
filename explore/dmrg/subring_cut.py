#!/usr/bin/env python3
"""Could a ring be split into interleaved sub-rings (even sites, odd sites), each still closed under a translation, to
avoid the 2^L states of a whole ring?  The cut between the two sub-rings of one ring crosses about twice as many bonds
as a cut between rings; this script measures what that does to the number of states (exact ground states; step 2).
Usage: subring_cut.py Lx Ly [J2] [square|triangular]"""
import sys
import numpy as np
from disentangle_count import ground_state, measures


def spectrum(states, psi, A, N):
    a = np.zeros(len(states), dtype=np.int64); b = np.zeros(len(states), dtype=np.int64); ia = ib = 0
    for s in range(N):
        bit = (states >> s) & 1
        if s in A:
            a |= bit << ia; ia += 1
        else:
            b |= bit << ib; ib += 1
    pc = np.array([bin(int(x)).count('1') for x in a]); lam = []
    for m in np.unique(pc):
        sel = np.nonzero(pc == m)[0]; ua, ra = np.unique(a[sel], return_inverse=True); ub, rb = np.unique(b[sel], return_inverse=True)
        M = np.zeros((len(ua), len(ub))); M[ra, rb] = psi[sel]; lam.append(np.linalg.svd(M, compute_uv=False)**2)
    lam = np.sort(np.concatenate(lam))[::-1]
    return lam/lam.sum()


if __name__ == '__main__':
    Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    kind = sys.argv[4] if len(sys.argv) > 4 else 'square'; N = Lx*Ly; xc = Lx//2
    E, states, psi = ground_state(Lx, Ly, J2, kind)
    cuts = {'between rings (the bond of ring DMRG)': set(range(xc*Ly)),
            'inside a ring, after half of its sites (a bond of snake DMRG)': set(range(xc*Ly + Ly//2)),
            'between the even and the odd sub-ring of one ring': set(range(xc*Ly)) | {xc*Ly + y for y in range(0, Ly, 2)}}
    print(f'{kind} cylinder of {Lx} rings x {Ly}' + (f', J2 = {J2}' if J2 else '') + f': E = {E:.8f}')
    for name, A in cuts.items():
        S, D = measures(spectrum(states, psi, A, N))
        print(f'  cut {name}: entropy {S:.4f}, states for discarded weight 1e-4 / 1e-6 / 1e-8: {D}')
