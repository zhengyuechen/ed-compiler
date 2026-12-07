"""Fresh-process ED workflows with an explicit persisted execution choice.

Primary timings start after Python imports/model construction and include choice
lookup/validation or tuning, fresh engine construction, and one energy solve.
Eigenvector reconstruction is separately timed. Parent process wall times also
include imports and verification and are retained as a distinct metric.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.ed.autolayout as auto
import edc.ed.execution as execution
import edc.ed.execution_cache as cached
import edc.ed.glayout as gl
import edc.hubbard.sym as hs
import edc.lattice.clusters as L


OPTIONS = dict(expected_products=200, memory_budget_bytes=512*2**20,
               max_layouts=4, repeats=5, sample_seconds=.01, tuning_seconds=30.)


def worker(mode, cache_path, seed):
    start = time.perf_counter()
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    model = cl.heisenberg(1., .2)
    model_seconds = time.perf_counter()-start
    args = (model, 12, cl, (0., 0.), 'X0', 1)
    start = time.perf_counter()
    if mode == 'default':
        e = gl.LayoutEngine(*args, device='cpu')
        report = None
    elif mode == 'estimated':
        e, report = auto.choose_layout(*args, policy='estimated')
    elif mode == 'joint_fresh':
        e, report = execution.choose_execution(*args, **OPTIONS)
    else:
        e, report = cached.choose_execution_cached(*args, cache_path=cache_path, **OPTIONS)
    before = time.perf_counter()-start
    t = time.perf_counter()
    energy, iterations, _ = hs.lanczos(e, tol=1e-12, rtol=1e-11,
                                       small=0, seed=seed, maxit=1000)
    solve = time.perf_counter()-t
    total = time.perf_counter()-start
    t = time.perf_counter()
    psi, reconstructed, residual = hs.ground_state_vector(e)
    verification = time.perf_counter()-t
    assert residual < 1e-7
    assert abs(reconstructed-energy) < 1e-9
    return dict(mode=mode, seed=seed, dimension=e.dim, parts=e.parts,
                model_seconds=model_seconds, before_solve_seconds=before,
                solve_seconds=solve, workflow_seconds=total,
                verification_seconds=verification, energy=energy, iterations=iterations,
                reconstructed_energy=reconstructed, residual=float(residual),
                state_sha256=hashlib.sha256(psi.tobytes()).hexdigest(),
                selection_report=report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', choices=['default','estimated','joint_fresh','joint_cache'])
    p.add_argument('--cache-path')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--output', default='research/joint_execution/execution_cache_results.json')
    args = p.parse_args()
    if args.worker:
        if args.worker == 'joint_cache' and not args.cache_path:
            p.error('cache worker requires --cache-path')
        print(json.dumps(worker(args.worker, args.cache_path, args.seed)), flush=True)
        return
    if args.repeats < 1:
        p.error('positive repeats required')
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    output = dict(case='kagome24 (4,0),(0,2), J1=1 J2=.2, nup12 k0 X0 flip+',
                  scope=__doc__, expected_products=200, repeats=args.repeats,
                  affinity=sorted(os.sched_getaffinity(0)),
                  omp_threads=os.environ.get('OMP_NUM_THREADS'),
                  blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
                  compiler_cache_scope='shared source libraries prepared before training and timed workers; explicit choice cache starts empty',
                  validation_scope='all training and timed workers; reconstructed eigenpairs and cross-policy energy agreement',
                  implementation_sha256={name:hashlib.sha256(((Path(__file__).resolve().parents[2]/'src'/name) if (Path(__file__).resolve().parents[2]/'src'/name).exists() else (Path(__file__).resolve().parents[2]/name)).read_bytes()).hexdigest()
                                         for name in ('edc/ed/execution.py','edc/ed/execution_cache.py','edc/ed/glayout.py',
                                                      'edc/ed/glayout_native.py','edc/ed/autolayout.py',
                                                      'edc/hubbard/sym.py','bench/ed/execution_cache.py')},
                  records=[])
    t = time.perf_counter()
    handles, variants = execution._prepare_shared(True)
    output['common_library_preparation_seconds'] = time.perf_counter()-t
    output['common_library_variants'] = variants

    def run(mode, path, seed):
        cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', mode,
               '--cache-path', str(path), '--seed', str(seed)]
        t = time.perf_counter()
        result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        elapsed = time.perf_counter()-t
        row = json.loads(result.stdout)
        row['process_wall_including_imports_and_verification_seconds'] = elapsed
        row['process_stderr'] = result.stderr
        return row

    with tempfile.TemporaryDirectory(prefix='edc-choice-bench-') as temp:
        path = Path(temp)/'choice.json'
        output['training'] = run('joint_cache', path, 42)
        assert not output['training']['selection_report']['cache_hit']
        assert output['training']['selection_report']['cache_write_error'] is None
        output['choice_cache_record'] = json.loads(path.read_text())
        target.write_text(json.dumps(output, indent=2)+'\n')
        modes = ['default','estimated','joint_fresh','joint_cache']
        for repeat in range(args.repeats):
            for mode in modes[repeat % len(modes):]+modes[:repeat % len(modes)]:
                row = run(mode, path, 42+repeat)
                row['repeat'] = repeat
                if mode == 'joint_cache':
                    assert row['selection_report']['cache_hit']
                    assert not row['selection_report']['calibration_is_current_measurement']
                output['records'].append(row)
                target.write_text(json.dumps(output, indent=2)+'\n')
                print(json.dumps({k:row[k] for k in ('mode','repeat','workflow_seconds','before_solve_seconds','solve_seconds','energy','residual')}),flush=True)
    validation_rows = [output['training'], *output['records']]
    energies = [r['energy'] for r in validation_rows]
    output['maximum_energy_difference'] = max(energies)-min(energies)
    output['maximum_residual'] = max(r['residual'] for r in validation_rows)
    output['maximum_reconstruction_energy_difference'] = max(
        abs(r['reconstructed_energy']-r['energy']) for r in validation_rows)
    assert output['maximum_energy_difference'] < 1e-9
    summary = {}
    for mode in modes:
        rows = [r for r in output['records'] if r['mode'] == mode]
        summary[mode] = {key:float(np.median([r[key] for r in rows])) for key in
                         ('workflow_seconds','before_solve_seconds','solve_seconds',
                          'process_wall_including_imports_and_verification_seconds')}
        summary[mode]['workflow_min_seconds'] = min(r['workflow_seconds'] for r in rows)
        summary[mode]['workflow_max_seconds'] = max(r['workflow_seconds'] for r in rows)
    for row in summary.values():
        row['workflow_speedup_vs_default'] = summary['default']['workflow_seconds']/row['workflow_seconds']
    output['summary'] = summary
    output['training_cost_is_separate_from_cached_hit_times'] = True
    target.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
