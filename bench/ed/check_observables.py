#!/usr/bin/env python3
"""K12 accuracy pilot. Run with --device gpu|cpu --out NEW_DIRECTORY. Needs QuSpin."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'bench' / 'ftlm')]
from edc.lattice.clusters import LatticeCluster
from edc.ed.dsf import path_spectrum
from observable_checks import excited, spectral, thermal
import thermo_post
from quspin.basis import spin_basis_1d
from quspin.operators import hamiltonian


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', choices=('cpu','gpu'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    cfg = ap.parse_args()
    d = cfg.out
    d.mkdir(parents=True, exist_ok=False)
    cl = LatticeCluster('kagome', (2, 0), (0, 2))
    model = cl.heisenberg(1.)
    q = np.array([np.pi, 0.])
    grid = np.linspace(0, 6, 301)
    eta = .08
    # QuSpin constructs a complete fixed-M block. No translation reduction in the reference.
    basis = spin_basis_1d(12, Nup=6, pauli=0)
    bonds = [[1., int(i), int(j)] for i, j in cl.bonds(1)]
    H = hamiltonian([[op, bonds] for op in ('xx','yy','zz')], [], basis=basis, dtype=np.float64).static
    levels, states = np.linalg.eigh(H.toarray())
    ev, vecs = eigsh(H, k=3, which='SA', tol=1e-12, v0=np.random.default_rng(42).normal(size=basis.Ns))
    ex = excited(H.dot, ev, vecs)
    ex['level_error'] = float(np.max(np.abs(ev-levels[:3])))
    assert max(*ex['residuals'], ex['gram_error'], ex['level_error']) < 1e-9, ex
    # QuSpin's site zero is the most significant bit of the basis label.
    z = ((np.asarray(basis.states, np.int64)[:,None] >> np.arange(11,-1,-1)) & 1) - .5
    phases = np.exp(1j*np.asarray([cl.position(i) for i in range(12)], float) @ q)
    weights = np.abs(states.T @ ((z @ phases)*states[:,0]))**2
    poles = levels - levels[0]
    exact = (eta / (np.pi*((grid[:,None]-poles)**2 + eta**2))) @ weights
    raw = path_spectrum(model, cl, (0.,0.), [q], nup=6, steps=160, device=cfg.device,
                        solver_tol=1e-12, maxiter=400, seed=42, omega=grid, eta=eta)
    spec = raw['results'][0]
    dsf = spectral(spec, exact)
    dsf.update(exact_weight_error=abs(float(weights.sum())-spec['norm2']),
               exact_first_error=abs(float(poles @ weights)-spec['direct_first_moment']),
               energy_error=abs(raw['E0']-float(levels[0])), ground_residual=raw['residual'])
    print('excited', ex, 'DSF', dsf, flush=True)
    np.savez(d/'dsf.npz', omega=grid, eta=eta, q=q, exact=exact, measured=spec['broadened'],
             poles=spec['poles'], weights=spec['weights'], exact_weights=weights, exact_poles=poles)
    assert max(dsf.values()) < 1e-8, dsf
    # Zero-field Hamiltonian, reweight at nonzero field using conserved magnetization.
    T = np.array([.25,.5,1.,2.])
    field = .2
    seeds = [1,2,3,4]
    rows = []
    for seed in [0]+seeds:
        path = d / f'thermo-{seed}.jsonl'
        cmd = [sys.executable, str(ROOT/'bench/ftlm/thermo_run.py'), 'kagome', '2,0,0,2', '1',
               '--nosym', '--seed', str(seed), '--dense', '0' if seed else '2000', '--R','0:4',
               '--NL','48', '--device', cfg.device, '--out', str(path)]
        print(cmd, flush=True)
        subprocess.run(cmd, check=True)
        data = thermo_post.load([path])
        assert abs(data.summary()['ln_total_weight_per_site']-np.log(2)) < 1e-12
        assert data.run['seed'] == seed
        rows.append(data.thermo(T, field)[0])
    stats = {k:thermal([r[k] for r in rows[1:]], rows[0][k], seeds) for k in ('C','S','chi','m')}
    report = dict(job=os.getenv('SLURM_JOB_ID'), requested_device=cfg.device, excited=ex, dsf=dsf,
                  T=T.tolist(), field=field, seeds=seeds, thermal=stats)
    (d/'accuracy.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    print('observable checks passed', flush=True)


if __name__ == '__main__':
    main()
