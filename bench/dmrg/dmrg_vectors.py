#!/usr/bin/env python3
"""Full-solve benchmark/profile for FP64 streamed DMRG Krylov vector operations.

Run on one available core with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=EDC_DMRG_THREADS=1.
Model/library preparation is reported separately.  Every timed solve uses a fresh
MPS and includes initialization, both warm-up sweeps, all main sweeps and planning.
The default five main sweeps include two closing sweeps at the original tighter
tolerance.  This finite-D/sweep benchmark does not assert ground-state convergence.
"""
import argparse
import cProfile
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import statistics
import sys
import time

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import scipy
import edc.dmrg.layer as ed


def state_hash(eng):
    digest = hashlib.sha256()
    for p, x in zip(eng.plan, eng.M):
        digest.update(p.DL.tobytes()); digest.update(p.DR.tobytes()); digest.update(x.tobytes())
    return digest.hexdigest()


def save(report, path):
    if path:
        out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_suffix(out.suffix+'.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n'); temporary.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--D', type=int, default=384)
    parser.add_argument('--case', choices=('kagome60', 'square24'), default='kagome60')
    parser.add_argument('--seeds', default='0,1')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--modes', default='numpy,streamed')
    parser.add_argument('--alphas', default='0.01,0.001,0.0001,0,0')
    parser.add_argument('--tol', type=float, default=3e-5)
    parser.add_argument('--contraction', choices=('baseline', 'cached', 'planned'), default='baseline')
    parser.add_argument('--profile', action='store_true', help='instrument every run; these times are not speedup measurements')
    parser.add_argument('--output', default='research/joint_execution/dmrg_vectors_results.json')
    args = parser.parse_args()
    modes = args.modes.split(','); seeds = list(map(int, args.seeds.split(','))); alphas = list(map(float, args.alphas.split(',')))
    assert args.repeats > 0 and args.D > 0 and alphas and set(modes) <= {'numpy', 'streamed'}
    start = time.perf_counter()
    model = ed.Model(ed.kagome_cylinder(7, 3) if args.case == 'kagome60' else ed.square_cylinder(6, 4, J2=0.5))
    model_seconds = time.perf_counter()-start
    start = time.perf_counter(); ed.library(model); library_seconds = time.perf_counter()-start
    # Warm the math runtime without reusing any tensor or solver result.
    ed.ground_state(model, 32, alphas=[0.0])
    report = dict(parameters=vars(args), case=args.case, N=model.lat.N, alphas=alphas, warmup_sweeps=2,
                  precision='FP64, original tolerances/truncation/MGS order and NumPy dot/norm',
                  timing='fresh engine, initialization and all sweeps; excludes model/library preparation and state hashing',
                  instrumented=args.profile, model_seconds=model_seconds, library_prepare_seconds=library_seconds,
                  environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                   platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
                                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'EDC_DMRG_THREADS')}),
                  records=[], summary=[])
    for seed in seeds:
        reference = None
        for rep in range(args.repeats):
            order = modes if rep % 2 == 0 else list(reversed(modes))
            for mode in order:
                gc.collect(); profiler = cProfile.Profile() if args.profile else None
                if profiler:
                    profiler.enable()
                start = time.perf_counter()
                energy, eng, info = ed.ground_state(model, args.D, seed=seed, alphas=alphas, tol=args.tol,
                                                   contraction=args.contraction, vector_ops=mode)
                elapsed = time.perf_counter()-start
                if profiler:
                    profiler.disable()
                    prefix = Path(args.output).with_suffix('').with_name(Path(args.output).stem+f'_{mode}_s{seed}_r{rep}')
                    prefix.parent.mkdir(parents=True, exist_ok=True)
                    profiler.dump_stats(str(prefix)+'.prof')
                    text = io.StringIO(); pstats.Stats(profiler, stream=text).strip_dirs().sort_stats('cumtime').print_stats()
                    Path(str(prefix)+'.txt').write_text(text.getvalue())
                signature = (energy, info['energies'], info['products'], info['bonds'], state_hash(eng))
                if reference is None:
                    reference = signature
                assert signature == reference, (seed, rep, mode, 'changed numerical trajectory/state')
                row = dict(seed=seed, repeat=rep, mode=mode, wall_seconds=elapsed, energy=energy,
                           state_sha256=signature[-1], info=info,
                           max_final_local_vector=max(p.size for p in eng.plan))
                report['records'].append(row)
                report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                save(report, args.output)
                print(json.dumps({k: row[k] for k in ('seed', 'repeat', 'mode', 'wall_seconds', 'energy')}), flush=True)
                del eng
        times = {mode: [r['wall_seconds'] for r in report['records'] if r['seed'] == seed and r['mode'] == mode] for mode in modes}
        medians = {mode: statistics.median(v) for mode, v in times.items()}
        entry = dict(seed=seed, median_wall_seconds=medians,
                     min_wall_seconds={mode: min(v) for mode, v in times.items()},
                     max_wall_seconds={mode: max(v) for mode, v in times.items()})
        if 'numpy' in medians and not args.profile:
            entry['speedup_vs_numpy'] = {mode: medians['numpy']/v for mode, v in medians.items()}
        report['summary'].append(entry); save(report, args.output)
    print(json.dumps({'summary': report['summary'], 'peak_rss_kib': report['peak_rss_kib']}), flush=True)


if __name__ == '__main__':
    main()
