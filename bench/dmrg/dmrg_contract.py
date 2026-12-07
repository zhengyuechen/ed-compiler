#!/usr/bin/env python3
"""Paired full-solve DMRG planning benchmark; compilation is reported separately.

Example (pin a free core; the cache path may be chosen independently):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=1 \
    taskset -c 2 python bench/dmrg/dmrg_contract.py --output research/automatic_layout/dmrg_results.json

Each timed run includes a fresh engine, MPS initialization, both warm-up sweeps,
all main sweeps, and plan construction.  The physics model and compiled library
are prepared once per case.  Seeds and sweep schedules are identical between
methods.  Cached state tensors or previous numerical solutions are never reused.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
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
    for p, tensor in zip(eng.plan, eng.M):
        digest.update(p.DL.tobytes()); digest.update(p.DR.tobytes())
        digest.update(tensor.tobytes())
    return digest.hexdigest()


def case(name):
    if name == 'square12':
        return ed.square_cylinder(3, 4), 64, 0
    if name == 'square24':
        return ed.square_cylinder(6, 4, J2=0.5), 160, 0
    if name == 'kagome16':
        return ed.kagome_cylinder(3, 2), 64, 0
    if name == 'kagome60':
        return ed.kagome_cylinder(7, 3), 192, 0
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', default='square12,square24,kagome16,kagome60')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seeds', default='0,1')
    parser.add_argument('--sweeps', type=int, default=9)
    parser.add_argument('--modes', default='baseline,cached,planned')
    parser.add_argument('--output')
    args = parser.parse_args()
    assert args.repeats > 0 and args.sweeps > 0
    modes = args.modes.split(',')
    assert 'baseline' in modes
    report = dict(
        benchmark='fresh-engine DMRG; same schedule, seed, precision and arithmetic',
        timing='wall includes engine initialization, warmup sweeps and main sweeps; excludes model construction and library compilation',
        environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                         platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
                         threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'EDC_DMRG_THREADS')}),
        parameters=vars(args), cases=[])
    for name in args.cases.split(','):
        lat, dimension, k = case(name)
        start = time.perf_counter(); model = ed.Model(lat); model_seconds = time.perf_counter()-start
        start = time.perf_counter(); ed.library(model); library_seconds = time.perf_counter()-start
        # A tiny throwaway solve warms the BLAS/runtime without preserving any MPS.
        ed.ground_state(model, min(32, dimension), sweeps=1)
        records = []; reference = {}
        for seed in map(int, args.seeds.split(',')):
            for rep in range(args.repeats):
                order = modes if rep % 2 == 0 else list(reversed(modes))
                for mode in order:
                    gc.collect()
                    start = time.perf_counter()
                    energy, eng, info = ed.ground_state(model, dimension, K=k, sweeps=args.sweeps, seed=seed, contraction=mode)
                    wall = time.perf_counter()-start
                    signature = (energy, info['energies'], info['products'], info['bonds'], state_hash(eng))
                    if seed not in reference:
                        reference[seed] = signature
                    assert signature == reference[seed], (name, seed, rep, mode, 'numerical trajectory changed')
                    row = dict(case=name, seed=seed, repeat=rep, mode=mode, wall_seconds=wall,
                               energy=energy, state_sha256=signature[-1], info=info)
                    records.append(row)
                    print(json.dumps({k: row[k] for k in ('case', 'seed', 'repeat', 'mode', 'wall_seconds', 'energy')}), flush=True)
                    del eng
        summary = []
        for seed in map(int, args.seeds.split(',')):
            times = {mode: [r['wall_seconds'] for r in records if r['seed'] == seed and r['mode'] == mode] for mode in modes}
            medians = {mode: statistics.median(v) for mode, v in times.items()}
            summary.append(dict(seed=seed, median_wall_seconds=medians,
                                speedup_vs_baseline={mode: medians['baseline']/v for mode, v in medians.items()},
                                min_wall_seconds={mode: min(v) for mode, v in times.items()},
                                max_wall_seconds={mode: max(v) for mode, v in times.items()}))
        report['cases'].append(dict(name=name, N=lat.N, D=dimension, K=k, model_seconds=model_seconds,
                                    library_prepare_seconds=library_seconds, records=records, summary=summary))
        report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if args.output:
            out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'summaries': {v['name']: v['summary'] for v in report['cases']}, 'peak_rss_kib': report['peak_rss_kib']}), flush=True)


if __name__ == '__main__':
    main()
