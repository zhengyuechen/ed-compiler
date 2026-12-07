"""Joint A+B experiment with the same model/sector; never multiply separate speedups."""
import argparse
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
import edc.lattice.clusters as L
from bench.ed.glayout_batch import old_batch, native_serial_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=11)
    parser.add_argument('--output', default='research/automatic_layout/joint_results.json')
    args = parser.parse_args()
    if args.width < 1 or args.repeats < 1:
        parser.error('positive width and repeats required')
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    model = cl.heisenberg(1., .2)
    candidates = auto.analyze_candidates(model, 12, cl, (0., 0.), 'X0', 1)
    baseline = next(c for c in candidates if c['baseline'])
    selected = min((c for c in candidates if c['eligible']), key=lambda c: c['estimated_cpu_traffic_bytes'])
    engines = {}
    setups = {}
    for name, c in [('default', baseline), ('selected', selected)]:
        t0 = time.perf_counter()
        engines[name] = gl.LayoutEngine(model, 12, cl, (0., 0.), 'X0', 1, parts=c['parts'])
        setups[name] = time.perf_counter()-t0
    e0 = engines['default']
    rng = np.random.default_rng(613)
    X = rng.standard_normal((e0.dim, args.width))
    Y = np.empty_like(X)
    functions, details = {}, {}
    for name, engine in engines.items():
        ref = np.empty_like(X)
        old_batch(engine, args.width)(X, ref)
        for kind, fn in [('loop', old_batch(engine, args.width)),
                         ('native_loop', native_serial_batch(engine, args.width)),
                         ('fused', engine.batched(args.width))]:
            fn(X, Y)
            err = float(np.max(np.abs(Y-ref)))
            assert err < 1e-11
            key = name+'_'+kind
            functions[key] = fn
            details[key] = dict(max_absolute_error=err, samples_seconds=[],
                                additional_workspace_bytes=fn.workspace_bytes,
                                engine_scalar_workspace_bytes=sum(a.nbytes for a in engine._buf),
                                engine_mapping_bytes=engine.stored_bytes)
    batch_sizes = {}
    for key, fn in functions.items():
        start = time.perf_counter(); fn(X, Y)
        seconds = max(time.perf_counter()-start, 1e-7)
        batch_sizes[key] = max(1, min(100, int(.06/seconds)))
    order = list(functions)
    for repeat in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            fn = functions[key]
            start = time.perf_counter()
            for _ in range(batch_sizes[key]):
                fn(X, Y)
            details[key]['samples_seconds'].append((time.perf_counter()-start)/batch_sizes[key])
    for key, row in details.items():
        samples = row['samples_seconds']
        row.update(median_seconds=float(np.median(samples)), min_seconds=min(samples),
                   max_seconds=max(samples), calls_per_sample=batch_sizes[key])
    reference_time = details['default_loop']['median_seconds']
    for key, row in details.items():
        row['speedup_vs_default_loop'] = reference_time/row['median_seconds']
    result = dict(model='kagome J1=1 J2=.2, (4,0),(0,2), nup12 k0 X0 flip+',
                  dimension=e0.dim, R=args.width, repeats=args.repeats,
                  device='cpu', affinity=sorted(os.sched_getaffinity(0)),
                  omp_threads=os.environ.get('OMP_NUM_THREADS'), blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
                  default_parts=baseline['parts'], selected_parts=selected['parts'],
                  setup_seconds=setups, results=details,
                  implementation_sha256={name: hashlib.sha256(((Path(__file__).resolve().parents[2]/'src'/name) if (Path(__file__).resolve().parents[2]/'src'/name).exists() else (Path(__file__).resolve().parents[2]/name)).read_bytes()).hexdigest()
                                         for name in ('edc/ed/autolayout.py', 'edc/ed/glayout.py')},
                  scope='resident warm kernels; excludes setup/search/allocation; equal symmetry subspace, different bases')
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
