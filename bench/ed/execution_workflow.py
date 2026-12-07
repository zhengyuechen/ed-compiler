"""Full scalar ED workflows and observed amortization on a retained engine.

Compare default, layout-only estimated/measured, and joint measured selection.
Each workflow builds a fresh engine once and then performs independent ordinary
ground_energy solves of the same Hamiltonian with different seeds.  Actual
cumulative wall times are recorded after 1, 4,
and 8 solves; no timing medians are multiplied to synthesize longer workloads.
All selectors use one fixed expected-products declaration, so these prefixes
measure amortization of the same deployment choice rather than reselecting it.

This is a warm-compiler-cache experiment: shared scalar/native libraries are
explicitly prepared before any candidate timing and that preparation is reported
separately.  Imports and model construction are outside each workflow.  Every
timed workflow includes its own planning, pilot measurements, final engine build,
and energy solves.  Reconstruction and residual checks run only after all timed
solves, from the saved Lanczos traces, and are separately reported for every run.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal  # shared solver import, before timing

import edc.ed.autolayout as edc_autolayout  # shared module imports, before timing
import edc.cli as cli
import edc.ed.execution as edc_execution
import edc.ed.glayout as gl
import edc.ed.glayout_native as native
import edc.hubbard.sym as hs


BASE = '''lattice kagome a1=4,0 a2=0,2
couplings J1=1 J2=0.2
sector Sz=0 k=0,0 irrep=X0 flip=+1
solve engine=layout device=cpu tol=1e-12
'''
MODES = ('default', 'layout_estimated', 'layout_measured', 'execution_measured')


def prepare_libraries():
    records = []
    for name, factory in (('scalar_layout', gl._cpu_library), ('native_wrapper', native._library)):
        for dtype in (np.uint8, np.uint16):
            start = time.perf_counter()
            factory(True, dtype)
            records.append(dict(implementation=name, real=True, code_dtype=np.dtype(dtype).name,
                                preparation_seconds=time.perf_counter()-start))
    return records


def mode_spec(mode, args):
    spec = cli.parse(BASE)
    sol = spec['solve']
    sol.update(expected_products=str(args.expected_products), layout_memory_mib='512',
               layout_candidates=str(args.candidates), layout_tuning_seconds=str(args.tuning_seconds),
               execution_repeats=str(args.pilot_repeats))
    if mode.startswith('layout_'):
        sol['layout_policy'] = mode.removeprefix('layout_')
    elif mode == 'execution_measured':
        sol['execution_policy'] = 'measured'
    return spec


def summarize(output):
    summary = {}
    for count in output['solve_count_prefixes']:
        by_mode = {}
        for mode in MODES:
            records = [row for row in output['records'] if row['mode'] == mode]
            total = [row['prefixes'][str(count)]['total_seconds'] for row in records]
            energy = [row['prefixes'][str(count)]['energy_phase_seconds'] for row in records]
            by_mode[mode] = dict(
                total_seconds_samples=total, median_total_seconds=float(np.median(total)),
                min_total_seconds=min(total), max_total_seconds=max(total),
                energy_phase_seconds_samples=energy,
                median_energy_phase_seconds=float(np.median(energy)),
                before_solve_seconds_samples=[row['before_solve_seconds'] for row in records],
                selected_choices=[dict(parts=len(row['parts']), strategy=row['strategy'],
                                       candidate_id=row['candidate_id']) for row in records],
            )
        reference = by_mode['default']['median_total_seconds']
        for mode, row in by_mode.items():
            row['total_speedup_vs_default'] = reference/row['median_total_seconds']
        summary[str(count)] = by_mode
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--counts', type=int, nargs='+', default=[1, 4, 8])
    p.add_argument('--expected-products', type=int, default=200)
    p.add_argument('--candidates', type=int, default=4)
    p.add_argument('--tuning-seconds', type=float, default=15.)
    p.add_argument('--pilot-repeats', type=int, default=5)
    p.add_argument('--output', default='research/joint_execution/execution_workflow.json')
    args = p.parse_args()
    if min(args.repeats, args.expected_products, args.candidates, args.pilot_repeats, *args.counts) < 1:
        p.error('repeats, products, candidates, pilot repeats, and counts must be positive')
    if args.tuning_seconds <= 0:
        p.error('tuning-seconds must be positive')
    counts = sorted(set(args.counts))
    setup_start = time.perf_counter()
    spec = cli.parse(BASE)
    kind, cl = cli.cluster(spec)
    model = cli.spin_model(spec, kind, cl)
    model_seconds = time.perf_counter()-setup_start
    prep = prepare_libraries()
    root = Path(__file__).resolve().parents[2]
    output = dict(
        case='kagome24 (4,0),(0,2), J1=1 J2=.2, nup12 k0 X0 flip+',
        device='cpu', affinity=sorted(os.sched_getaffinity(0)),
        omp_threads=os.environ.get('OMP_NUM_THREADS'),
        blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
        compiler_cache=os.environ.get('EDC_CACHE'),
        shared_library_preparation=prep,
        shared_library_preparation_seconds=sum(row['preparation_seconds'] for row in prep),
        model_construction_seconds=model_seconds,
        scope=('fresh engine per mode/repetition; cumulative measured planning/tuning/final-build/ordinary-energy-solve '
               'wall time at each prefix; warm compiler cache; imports/model creation/common library preparation '
               'outside timed workflows and preparation separately reported; all vector reconstruction after the '
               'timed energy phase'),
        solver='LayoutEngine.ground_energy (ordinary scalar Lanczos, no block/batch solver)',
        energy_tolerance=1e-12, relative_ritz_residual_tolerance=1e-11, max_iterations=1000,
        expected_products=args.expected_products, max_layouts=args.candidates,
        tuning_seconds=args.tuning_seconds, execution_pilot_repeats=args.pilot_repeats,
        solve_count_prefixes=counts, repeats=args.repeats,
        expected_work_scope=('one fixed expected_products declaration for every selector and every prefix; longer '
                             'prefixes measure reuse of the same plan and Hamiltonian with independent random starts, '
                             'without running a new search or retuning couplings'),
        seed_scope=('same numeric seed across layouts is the same random-number label, not the same physical initial '
                    'state in differently ordered compact bases; tolerances and per-solve seed schedule are matched'),
        validation_scope=('energies compared across all runs; every saved Lanczos trace reconstructed afterward; '
                          'a small residual validates the computed eigenpair but by itself does not prove it is the '
                          'lowest state'),
        implementation_sha256={name: hashlib.sha256(((root/'src'/name) if (root/'src'/name).exists() else (root/name)).read_bytes()).hexdigest() for name in
                               ('edc/cli.py', 'edc/ed/execution.py', 'edc/ed/autolayout.py', 'edc/ed/glayout.py',
                                'edc/ed/glayout_native.py', 'bench/ed/execution_workflow.py')}, records=[],
    )
    energies = []
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(args.repeats):
        shift = repeat % len(MODES)
        for mode in MODES[shift:]+MODES[:shift]:
            spec = mode_spec(mode, args)
            gc.collect()
            start = time.perf_counter()
            e = cli._layout_engine(spec, model, 12, cl, (0., 0.), 'X0', 1, 'cpu', None)
            before_solve = time.perf_counter()-start
            traces, solves, prefixes = [], [], {}
            energy_start = time.perf_counter()
            for index in range(max(counts)):
                seed = 42+100*repeat+index
                solve_start = time.perf_counter()
                energy, iterations, solver_seconds = e.ground_energy(
                    tol=1e-12, rtol=1e-11, seed=seed, maxit=1000)
                solved = time.perf_counter()
                solves.append(dict(index=index, seed=seed, energy=float(energy), iterations=int(iterations),
                                   solve_seconds=solved-solve_start, solver_reported_seconds=solver_seconds))
                # A new solve creates its own coefficient lists; saved traces are
                # small (no retained Krylov vectors), and replay happens later.
                traces.append(e._lanczos)
                if index+1 in counts:
                    prefixes[str(index+1)] = dict(
                        total_seconds=solved-start, energy_phase_seconds=solved-energy_start,
                        products=sum(row['iterations'] for row in solves))
            validation_start = time.perf_counter()
            for trace, row in zip(traces, solves):
                e._lanczos = trace
                check_start = time.perf_counter()
                psi, reconstructed, residual = hs.ground_state_vector(e)
                row.update(reconstruction_seconds=time.perf_counter()-check_start,
                           reconstructed_energy=float(reconstructed), explicit_residual=float(residual))
                del psi
                if residual >= 1e-7 or abs(reconstructed-row['energy']) >= 1e-9:
                    raise AssertionError(('reconstruction check', mode, repeat, row))
                energies.append(row['energy'])
            validation = time.perf_counter()-validation_start
            if max(energies)-min(energies) >= 1e-9:
                raise AssertionError(('energy mismatch', max(energies)-min(energies)))
            reports = {}
            cli._selection_reports(e, reports)
            selection = reports.get('execution_selection', reports.get('layout_selection'))
            strategy = selection.get('selected_strategy', 'original') if selection else 'original'
            candidate = selection.get('selected_candidate_id') if selection else None
            row = dict(mode=mode, repeat=repeat, dimension=e.dim, parts=e.parts,
                       strategy=strategy, candidate_id=candidate,
                       before_solve_seconds=before_solve, prefixes=prefixes, solves=solves,
                       validation_seconds=validation, selection_report=selection)
            output['records'].append(row)
            output['maximum_energy_difference'] = max(energies)-min(energies)
            output['maximum_explicit_residual'] = max(s['explicit_residual'] for r in output['records'] for s in r['solves'])
            output['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
            output['peak_rss_scope'] = 'Linux process high-water mark across all completed modes, not a per-layout allocation measurement'
            # Preserve completed runs even if a later measurement is interrupted.
            target.write_text(json.dumps(output, indent=2)+'\n')
            print(json.dumps(dict(mode=mode, repeat=repeat, parts=e.p, strategy=strategy,
                                  before_solve_seconds=before_solve, prefixes=prefixes,
                                  validation_seconds=validation)), flush=True)
            del e, traces
    output['summary'] = summarize(output)
    target.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(dict(summary=output['summary'])), flush=True)


if __name__ == '__main__':
    main()
