#!/usr/bin/env python3
"""Independent physics and FP64 rounding checks for streamed DMRG vector updates."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np

import edc_dmrg as ed
from test_dmrg_contract import spin_action, spin_state


def state_hash(eng):
    h = hashlib.sha256()
    for p, x in zip(eng.plan, eng.M):
        h.update(p.DL.tobytes()); h.update(p.DR.tobytes()); h.update(x.tobytes())
    return h.hexdigest()


def rounding_checks(lib):
    # Unfused: (1+2^-27)*(1-2^-27) rounds to 1, and subtracting gives zero.
    # FMA would retain the 2^-54 difference.  Exercise vectorized and tail paths.
    alpha = 1.0 + 2.0**-27
    x = np.full(1031, 1.0 - 2.0**-27)
    ref = np.ones(x.size); out = ref.copy(); ref -= alpha*x
    lib.vector_sub(x.size, alpha, ed._p(x), ed._p(out))
    assert ref.tobytes() == out.tobytes() and np.count_nonzero(out) == 0, 'FMA changed subtraction rounding'
    vectors = [np.ones(x.size), x]
    coefficients = np.array([1.0, -alpha])
    pointers = (ctypes.c_void_p*len(vectors))(*(ed._p(v) for v in vectors))
    ref = sum(c*v for c, v in zip(coefficients, vectors))
    lib.vector_sum(x.size, len(vectors), ed._p(coefficients), pointers, ed._p(out))
    assert ref.tobytes() == out.tobytes(), 'FMA changed combination rounding'
    rng = np.random.default_rng(1204)
    for n in (0, 1, 3, 16, 17, 127, 1031, 590964):
        for alpha in (0.0, -0.0, float(rng.standard_normal())):
            x = rng.standard_normal(n); out = rng.standard_normal(n); ref = out.copy()
            ref -= alpha*x
            lib.vector_sub(n, alpha, ed._p(x), ed._p(out))
            assert ref.tobytes() == out.tobytes(), ('vector_sub', n, alpha)
    for n in (0, 1, 17, 1031):
        vectors = [rng.standard_normal(n) for _ in range(7)]
        coefficients = rng.standard_normal(7)
        pointers = (ctypes.c_void_p*len(vectors))(*(ed._p(v) for v in vectors))
        ref = sum(c*v for c, v in zip(coefficients, vectors)); out = np.empty(n)
        lib.vector_sum(n, len(vectors), ed._p(coefficients), pointers, ed._p(out))
        assert ref.tobytes() == out.tobytes(), ('vector_sum', n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='research/joint_execution/dmrg_vectors_validation.json')
    args = parser.parse_args()
    model = ed.Model(ed.square_cylinder(3, 4))
    lib, _ = ed.library(model)
    rounding_checks(lib)
    # Explicitly exhaust the iteration budget: V can have one vector more than y.
    for maxit in (1, 2, 5):
        engines = [ed.DMRG(model, 6, K=1, seed=9, vector_ops=mode) for mode in ('mgs', 'streamed')]
        energies = [eng.solve(0, tol=0.0, maxit=maxit) for eng in engines]
        assert energies[0] == energies[1]
        assert engines[0].stats['products'] == engines[1].stats['products'] == maxit
        assert state_hash(engines[0]) == state_hash(engines[1])
    cases = [
        ('square-Sz0', ed.square_cylinder(3, 4), 1.0, True, 6, 0),
        ('square-Sz1', ed.square_cylinder(3, 4), 1.0, True, 7, 2),
        ('kagome', ed.kagome_cylinder(3, 2), 1.0, True, 8, 1),
        ('kagome-far-XXZ', ed.kagome_cylinder(3, 2, J2=0.2), 0.7, True, 6, 0),
        ('no-momentum', ed.square_cylinder(3, 4, J2=0.2), 0.8, False, 6, 0),
        ('flat-band', ed.kagome_cylinder(2, 3, tail=True), 1.0, True, 17, 1),
    ]
    rows = []
    for name, lat, delta, momentum, nup, k in cases:
        model = ed.Model(lat, Delta=delta, momentum=momentum)
        exact = (ed.exact_levels(lat.global_bonds(), lat.N, nup, delta,
                                tperm=lat.translation(), c=lat.c)[k] if momentum
                 else ed.exact_levels(lat.global_bonds(), lat.N, nup, delta))
        for seed in (0, 1):
            reference = None
            for mode in ('mgs', 'streamed', 'numpy'):
                energy, eng, info = ed.ground_state(model, 128, seed=seed, nup=nup, K=k,
                                                   tol=1e-9, vector_ops=mode)
                psi = spin_state(eng); residual = float(np.linalg.norm(spin_action(model, psi)-energy*psi))
                assert abs(np.linalg.norm(psi)-1.0) < 2e-10
                assert abs(energy-exact) < 2e-8 and residual < 2e-7, (name, seed, mode, energy-exact, residual)
                signature = (energy, info['energies'], info['products'], info['bonds'], state_hash(eng))
                if mode == 'numpy':                                    # the default path: other rounding, same levels
                    pass
                elif reference is None:
                    reference = signature
                else:
                    assert signature == reference, (name, seed, 'different state or convergence trajectory')
                rows.append(dict(case=name, seed=seed, mode=mode, energy=energy, exact=exact,
                                 error=energy-exact, residual=residual, products=info['products'],
                                 state_sha256=signature[-1]))
            print(json.dumps(rows[-1]), flush=True)
    # Combination with the prior sparse-slab experiment retains the same arithmetic.
    model = ed.Model(ed.kagome_cylinder(3, 2, J2=0.2), Delta=0.7)
    signatures = []
    for mode in ('mgs', 'streamed'):
        energy, eng, info = ed.ground_state(model, 96, vector_ops=mode, contraction='planned')
        signatures.append((energy, info['energies'], info['products'], state_hash(eng)))
    assert signatures[0] == signatures[1]
    report = dict(precision='FP64; separate multiply/add or subtract rounding; original modified Gram-Schmidt order',
                  rounding_checks='passed, including adversarial FMA cancellation and vector tails',
                  exhausted_maxit_checks=[1, 2, 5], planned_contraction_combination='bitwise identical',
                  max_energy_error=max(abs(r['error']) for r in rows),
                  max_full_spin_residual=max(r['residual'] for r in rows), results=rows)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}), flush=True)


if __name__ == '__main__':
    main()
