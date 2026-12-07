"""Complete default/estimated/measured workflows, with search and rebuild charged.

Compilation is prepared once before this warm-compiler-cache experiment and its
time is recorded separately. Each timed workflow creates a fresh engine. The
residual reconstruction is performed after the timed energy solve and reported
separately, consistently for all modes.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.hubbard.sym as hs
import edc.lattice.clusters as L


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--output', default='research/automatic_layout/selection_workflow_final.json')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('positive repeats required')
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    model = cl.heisenberg(1., .2)
    start = time.perf_counter()
    for code_type in (np.uint8, np.uint16):
        gl._cpu_library(True, code_type)
    prep = time.perf_counter()-start
    output = dict(
        case='kagome24 (4,0),(0,2), J1=1 J2=.2, nup12 k0 X0 flip+',
        device='cpu', affinity=sorted(os.sched_getaffinity(0)),
        omp_threads=os.environ.get('OMP_NUM_THREADS'),
        blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
        shared_library_preparation_seconds=prep,
        scope='fresh engine per run; complete planning/tuning/setup/energy-solve wall time; warm compiler cache; model already built; residual reconstruction separately timed',
        energy_tolerance=1e-12, relative_ritz_residual_tolerance=1e-11,
        expected_products=200, repeats=args.repeats, records=[],
        implementation_sha256={name: hashlib.sha256(((Path(__file__).resolve().parents[2]/'src'/name) if (Path(__file__).resolve().parents[2]/'src'/name).exists() else (Path(__file__).resolve().parents[2]/name)).read_bytes()).hexdigest()
                               for name in ('edc/ed/autolayout.py', 'edc/ed/glayout.py')},
    )
    modes = ['default', 'estimated', 'measured']
    energies = []
    for repeat in range(args.repeats):
        for mode in modes[repeat % 3:]+modes[:repeat % 3]:
            gc.collect()
            start = time.perf_counter()
            if mode == 'default':
                e = gl.LayoutEngine(model, 12, cl, (0., 0.), 'X0', 1, device='cpu')
                report = None
            else:
                e, report = auto.choose_layout(
                    model, 12, cl, (0., 0.), 'X0', 1,
                    policy=mode, expected_matvecs=200,
                    memory_budget_bytes=512*2**20, max_measured_candidates=4,
                    tuning_seconds=15, timing_repeats=5,
                )
            before_solve = time.perf_counter()-start
            solve_start = time.perf_counter()
            energy, iterations, _ = hs.lanczos(e, tol=1e-12, rtol=1e-11,
                                               small=0, seed=42+repeat, maxit=1000)
            solve = time.perf_counter()-solve_start
            total = time.perf_counter()-start
            check_start = time.perf_counter()
            psi, reconstructed, residual = hs.ground_state_vector(e)
            check = time.perf_counter()-check_start
            assert residual < 1e-7
            energies.append(energy)
            assert max(energies)-min(energies) < 1e-9
            row = dict(mode=mode, repeat=repeat, seed=42+repeat, dimension=e.dim,
                       parts=e.parts, energy=energy, iterations=iterations,
                       before_solve_seconds=before_solve, solve_seconds=solve,
                       total_seconds=total, reconstruction_seconds=check,
                       reconstructed_energy=reconstructed, explicit_residual=float(residual),
                       selection_report=report)
            output['records'].append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ('parts', 'selection_report')}), flush=True)
            del psi, e
    summary = {}
    for mode in modes:
        records = [r for r in output['records'] if r['mode'] == mode]
        walls = [r['total_seconds'] for r in records]
        summary[mode] = dict(median_total_seconds=float(np.median(walls)),
                             min_total_seconds=min(walls), max_total_seconds=max(walls),
                             median_before_solve_seconds=float(np.median([r['before_solve_seconds'] for r in records])),
                             median_solve_seconds=float(np.median([r['solve_seconds'] for r in records])))
    reference = summary['default']['median_total_seconds']
    for mode in modes:
        summary[mode]['total_speedup_vs_default'] = reference/summary[mode]['median_total_seconds']
    output['summary'] = summary
    output['maximum_energy_difference'] = max(energies)-min(energies)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(dict(summary=summary)), flush=True)


if __name__ == '__main__':
    main()
