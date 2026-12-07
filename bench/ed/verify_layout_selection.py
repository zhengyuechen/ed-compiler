"""Independent-engine check of the 24-site automatic-layout experiment.

SubEngine uses another canonical basis/transition implementation. This compares
energies and explicit residuals, not raw eigenvectors in different bases.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.hubbard.sym as hs
import edc.lattice.clusters as L
import edc.ed.sub as edc_sub


def main():
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    m = cl.heisenberg(1.0, .2)
    output = dict(base_commit='18e054fea7d784183d3ea4b6be416b715d298d8f',
                  lattice='kagome', A1=[4, 0], A2=[0, 2], J1=1., J2=.2,
                  device='cpu', seed=42, records=[])
    for nup, flip in ((12, 1), (13, 0)):
        candidates = auto.analyze_candidates(m, nup, cl, (0., 0.), 'X0', flip)
        baseline = next(c for c in candidates if c['baseline'])
        selected = min((c for c in candidates if c['eligible']),
                       key=lambda c: c['estimated_cpu_traffic_bytes'])
        sector = dict(nup=nup, flip=flip, k=[0., 0.], irrep='X0', engines=[])
        for name, candidate in [('sub', None), ('default_layout', baseline), ('estimated_layout', selected)]:
            t0 = time.perf_counter()
            if candidate is None:
                e = edc_sub.SubEngine(m, nup, cl, (0., 0.), 'X0', flip,
                                     device='cpu', stored=0)
            else:
                e = gl.LayoutEngine(m, nup, cl, (0., 0.), 'X0', flip,
                                    device='cpu', parts=candidate['parts'])
            setup = time.perf_counter()-t0
            E, iterations, _ = hs.lanczos(e, tol=1e-12, rtol=1e-11,
                                         small=0, seed=42, maxit=1000)
            psi, energy, reported = hs.ground_state_vector(e)
            hpsi = np.zeros_like(psi)
            e.matvec(psi, hpsi)
            residual = float(np.linalg.norm(hpsi-E*psi))
            assert residual < 1e-7
            record = dict(engine=name, dimension=e.dim, energy=E,
                          iterations=iterations, setup_seconds=setup,
                          explicit_residual=residual, reconstructed_energy=energy,
                          reconstruction_reported_residual=float(reported))
            if candidate is not None:
                record.update(parts=e.parts, selected_candidate_id=candidate['candidate_id'])
            sector['engines'].append(record)
            print(json.dumps(dict(nup=nup, **record)), flush=True)
            del e, psi, hpsi
            gc.collect()
        energies = [r['energy'] for r in sector['engines']]
        sector['maximum_energy_difference'] = max(energies)-min(energies)
        assert sector['maximum_energy_difference'] < 1e-9
        output['records'].append(sector)
        Path('research/automatic_layout/independent_verification.json').write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    main()
