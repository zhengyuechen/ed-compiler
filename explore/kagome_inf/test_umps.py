#!/usr/bin/env python3
"""umps.py on the two-leg ladder.

    test_umps.py [ENGINE_DIR]

Ladder: rungs = layers of two spins (the engine's cylinder of circumference 2; the label K is the parity under the
exchange of the two legs: rung singlet K = 1, rung triplets K = 0), rung coupling J_perp, leg coupling J_leg.  Unit cell
of two rungs (a product of rung singlets carries K = 1 per rung, so the bond labels repeat after two rungs).

1. J_leg = 0: the ground state is the product of rung singlets, energy -3/4 J_perp per rung, bond dimension 1.
2. J_leg = J_perp = 1: sector sizes from a finite ladder of 40 rungs of the engine; energy per spin against -0.578043
   (DMRG value quoted from memory, not looked up again; the compiler's ED of periodic ladders of 12, 14, 16 rungs gives
   -0.578372, -0.578182, -0.578103, which extrapolates geometrically to -0.57805)."""
import sys, os
from fractions import Fraction
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); V = next((a for a in sys.argv[1:] if not a.startswith('-')), os.path.join(here, '..', '..')); sys.path.insert(0, V); sys.path.insert(0, here)
import edc.dmrg.layer as ed
import umps


def ladder(Lx, Jperp, Jleg):
    bonds = [(x, 0, x, 1, Jperp) for x in range(Lx)] + ([(x, y, x+1, y, Jleg) for x in range(Lx-1) for y in range(2)] if Jleg else [])
    return ed.Lattice(2, [[Fraction(0), Fraction(1)] for _ in range(Lx)], bonds, 0, f'two-leg ladder, {Lx} rungs, J_perp = {Jperp}, J_leg = {Jleg}')


if __name__ == '__main__':
    # ---- 1. decoupled rungs
    model = ed.Model(ladder(4, 1.0, 0.0)); cell = umps.Cell(ed, model, [0, 1]); psi = umps.Uniform.random(cell, [{(0, 0): 1}, {(0, 1): 1}]); e = psi.vumps(tol=1e-12, maxit=20)
    print(f'decoupled rungs: energy per cell of two rungs {e:.12f} (exact -1.5), {len(psi.history)} iterations'); assert abs(e+1.5) < 1e-11

    # ---- 2. isotropic ladder: sectors grown in stages from the finite engine's sector sizes at D = 4, 8, 16, 32
    cell = None; psi = None; rows = []
    for D in (4, 8, 16, 32):
        Lx = 40; lat = ladder(Lx, 1.0, 1.0); model = ed.Model(lat); E, eng, info = ed.ground_state(model, D, nup=Lx, K=0, seed=0)
        dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
        if psi is None:
            cell = umps.Cell(ed, model, [0, 1]); best = None
            for seed in (1, 2, 3):                                           # the smallest stage from three random starts: keep the lowest
                cand = umps.Uniform.random(cell, dims, seed=seed); cand.vumps(tol=1e-8, maxit=200)
                if best is None or cand.e < best.e:
                    best = cand
            psi = best
        else:
            psi.grow(dims); psi.vumps(tol=1e-9, maxit=300, log=print if '-v' in sys.argv else None)
        rows.append((D, [sum(d.values()) for d in psi.dims], psi.e/4, len(psi.history), psi.history[-1]['error']))
        print(f'isotropic ladder, sectors of the finite state at D = {D} (bond dimensions {rows[-1][1]}): energy per spin {psi.e/4:.10f}, {rows[-1][3]} iterations, last error {rows[-1][4]:.1e}, '
              f'eL - eR {psi.env_info["eL"]-psi.env_info["eR"]:+.1e}', flush=True)
    rng = np.random.default_rng(5)                                        # the grouped form of H_AC used by vumps against the block-by-block form
    for l in range(psi.L):
        x = {k: rng.standard_normal(v.shape) for k, v in psi.AC[l].items()}; mv, pk, un, n = psi.ac_operator(l); y1 = psi.h_ac(l, x); y2 = un(mv(pk(x))); d = max(float(np.abs(y1[k]-y2[k]).max()) for k in x)
        assert d < 1e-11, d
    print(f'the two forms of the centre-tensor Hamiltonian agree to {d:.0e}')
    assert all(rows[a+1][2] <= rows[a][2]+1e-9 for a in range(len(rows)-1)) and abs(rows[-1][2]+0.578043) < 2e-5, 'known energy per spin of the two-leg ladder: -0.578043'
    print('umps: ground states of the ladder agree (known energy per spin -0.578043)')
