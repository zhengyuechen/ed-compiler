#!/usr/bin/env python3
"""CPU exploration of symbolic layout planning, including negative results.

Suggested invocation:
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_CACHE=/tmp/edc-auto \
  python bench/ed/auto_layout.py --output research/automatic_layout/autolayout_results.json

Every candidate is recorded, including guard rejections. Both shared CPU kernel
code-width variants are explicitly prepared before candidate setup timing;
preparation is reported separately and charged to tuning. Timings use one
CPU/thread, median samples, explicit setup, and repeated
Lanczos solves at identical tolerances. Candidate tuning is not free.
"""
import argparse
import gc
import json
import math
import os
import platform
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.hubbard.sym as hs
import edc.lattice.clusters as L


CASES = {
    'kagome12': ('kagome', (2, 0), (0, 2), (0., 0.), 1),
    'kagome18': ('kagome', (3, 0), (0, 2), (0., 0.), 1),
    'square16': ('square', (4, 0), (0, 4), (0., 0.), 1),
    'square24': ('square', (6, 0), (0, 4), (0., 0.), 1),
    'kagome24': ('kagome', (4, 0), (0, 2), (0., 0.), 1),
    'square24_complex': ('square', (6, 0), (0, 4), (2*np.pi/3, 0.), 0),
}


def independent_dimension(perms, chars, nup, flip):
    """Separate fixed-point DP for cases whose real characters are rational.

    This uses neither the planner's polynomial helpers nor its cyclotomic code.
    Real character parts in the selected large examples are 0, +/-1/2 or +/-1.
    """
    total = Fraction(0)
    for perm, ch in zip(perms, chars):
        unused = set(range(len(perm)))
        lengths = []
        while unused:
            first = min(unused)
            x, length = first, 0
            while x in unused:
                unused.remove(x)
                length += 1
                x = int(perm[x])
            lengths.append(length)
        counts = {0: 1}
        for length in lengths:
            nxt = dict(counts)
            for weight, count in counts.items():
                nxt[weight+length] = nxt.get(weight+length, 0)+count
            counts = nxt
        trace = counts.get(nup, 0)
        if flip and all(length % 2 == 0 for length in lengths):
            trace += flip*2**len(lengths)
        re = Fraction(float(ch.real)).limit_denominator(2)
        if abs(float(re)-float(ch.real)) > 1e-10:
            raise ValueError('selected independent check requires rational real characters')
        total += re*trace
    total /= len(perms)*(2 if flip else 1)
    assert total.denominator == 1
    return total.numerator


def symbolic_large():
    """Known README/example geometries; construct no LayoutEngine or vectors."""
    import edc.lattice.square as edc_lattice
    cases = [
        ('kagome36_example', L.LatticeCluster('kagome', (2, 2), (-2, 4)),
         (np.pi/3, 5*np.pi/3), 'X0', 19, 0, .12, 'examples/kagome36_layout.edc'),
        ('square40_example', edc_lattice.Cluster((6, 2), (-2, 6)),
         (0., 0.), 'A1', 20, 1, .5, 'examples/n40_j1j2_layout.edc'),
    ]
    output = []
    for name, cl, k, irrep, nup, flip, j2, example in cases:
        model = cl.j1j2(1., j2) if hasattr(cl, 'j1j2') else cl.heisenberg(1., j2)
        start = time.perf_counter()
        candidates = auto.analyze_candidates(model, nup, cl, k, irrep, flip,
                                            memory_budget_bytes=512*2**20)
        elapsed = time.perf_counter()-start
        perms, chars, _ = cl.group(k, irrep)
        independent = independent_dimension(perms, chars, nup, flip)
        assert all(c['dimension'] == independent for c in candidates)
        output.append(dict(name=name, example=example, N=cl.N, k=list(k),
                           irrep=irrep, nup=nup, flip=flip, J2=j2,
                           independent_character_dimension=independent,
                           planning_seconds=elapsed, memory_guard_bytes=512*2**20,
                           admitted=sum(c['eligible'] for c in candidates),
                           rejected=sum(not c['eligible'] for c in candidates),
                           candidates=candidates,
                           no_hilbert_state_enumeration=True,
                           gpu_timing_or_memory_admission_inferred=False))
    return output


def run_case(name, memory_budget, seed_count):
    kind, A, B, k, flip = CASES[name]
    cl = L.LatticeCluster(kind, A, B)
    irrep = next(iter(cl.irrep_table(k)))
    model = cl.heisenberg(1., .2)
    plan_start = time.perf_counter()
    candidates = auto.analyze_candidates(model, cl.N//2, cl, k, irrep, flip,
                                        memory_budget_bytes=memory_budget)
    planning = time.perf_counter()-plan_start
    records = []
    ref_energy = None
    exploration_start = time.perf_counter()
    common_preparation_seconds = 0.0
    common_preparation_variants = []
    prepared_libraries = []
    eligible = [c for c in candidates if c['eligible']]
    if eligible:
        prepare_start = time.perf_counter()
        real = bool(eligible[0]['real'])
        for code_dtype in (np.uint8, np.uint16):
            prepared_libraries.append(gl._cpu_library(real, code_dtype))
            common_preparation_variants.append(dict(real=real, code_dtype=np.dtype(code_dtype).name))
        common_preparation_seconds = time.perf_counter()-prepare_start
    for c in candidates:
        if not c['eligible']:
            continue
        start = time.perf_counter()
        e = gl.LayoutEngine(model, cl.N//2, cl, k, irrep, flip,
                            parts=c['parts'], device='cpu', chunk=65536)
        setup = time.perf_counter()-start
        assert e.dim == c['dimension']
        assert sum(e.expanded.values()) == c['expanded_entries']
        timing = auto.measure_matvec(e, repeats=7, min_sample_seconds=.02)
        solves = []
        for seed in range(42, 42+seed_count):
            start = time.perf_counter()
            E, iterations, _ = hs.lanczos(e, tol=1e-12, rtol=1e-11,
                                         small=0, seed=seed, maxit=1000)
            solves.append(dict(seed=seed, energy=E, iterations=iterations,
                               seconds=time.perf_counter()-start))
        psi, Echeck, residual = hs.ground_state_vector(e)
        energy = float(np.median([s['energy'] for s in solves]))
        if ref_energy is None:
            ref_energy = energy
        assert abs(energy-ref_energy) < 1e-9, (name, c['candidate_id'], energy, ref_energy)
        assert residual < 1e-7, (name, c['candidate_id'], residual)
        record = dict(candidate_id=c['candidate_id'], baseline=c['baseline'],
                      p=c['p'], w=c['w'], setup_seconds=setup,
                      timing=timing, solves=solves, energy=energy,
                      energy_difference_from_baseline=energy-ref_energy,
                      verified_residual=float(residual),
                      median_solve_seconds=float(np.median([s['seconds'] for s in solves])),
                      stored_table_bytes=int(e.stored_bytes))
        record['setup_plus_median_solve_seconds'] = setup+record['median_solve_seconds']
        records.append(record)
        print(json.dumps(dict(case=name, candidate_id=c['candidate_id'], baseline=c['baseline'],
                              p=c['p'], w=c['w'], setup=setup,
                              matvec=timing['median_seconds'], solve=record['median_solve_seconds'],
                              energy=energy, residual=residual)), flush=True)
        del psi, e
        gc.collect()
    exploration = time.perf_counter()-exploration_start
    baseline = next((r for r in records if r['baseline']), None)
    if not records:
        return dict(name=name, candidates=candidates, planning_seconds=planning, records=[],
                    common_preparation_seconds=common_preparation_seconds,
                    common_preparation_variants=common_preparation_variants)
    fastest = min(records, key=lambda r: r['timing']['median_seconds'])
    fastest_solve = min(records, key=lambda r: r['median_solve_seconds'])
    cheapest_e2e = min(records, key=lambda r: r['setup_plus_median_solve_seconds'])
    estimated = min((c for c in candidates if c['eligible']), key=lambda c: c['estimated_cpu_traffic_bytes'])
    summary = dict(estimated_choice=estimated['candidate_id'],
                   fastest_matvec_choice=fastest['candidate_id'],
                   fastest_solve_choice=fastest_solve['candidate_id'],
                   fastest_setup_plus_solve_choice=cheapest_e2e['candidate_id'])
    if baseline:
        saved = baseline['timing']['median_seconds']-fastest['timing']['median_seconds']
        tune_only = sum(r['setup_seconds']+sum(r['timing']['samples_seconds'])*r['timing']['calls_per_sample']
                        for r in records)+planning+common_preparation_seconds
        summary.update(matvec_speedup=baseline['timing']['median_seconds']/fastest['timing']['median_seconds'],
                       solve_speedup=baseline['median_solve_seconds']/fastest_solve['median_solve_seconds'],
                       setup_plus_solve_speedup=baseline['setup_plus_median_solve_seconds']/cheapest_e2e['setup_plus_median_solve_seconds'],
                       tuning_cost_lower_bound_seconds=tune_only,
                       tuning_break_even_matvecs_lower_bound=max(0., tune_only+fastest['setup_seconds']-baseline['setup_seconds'])/saved if saved > 0 else None,
                       discovery_only_break_even_matvecs=planning/saved if saved > 0 else None,
                       one_shot_with_exhaustive_tuning_lower_bound_seconds=tune_only+cheapest_e2e['setup_plus_median_solve_seconds'])
        saved_solve = baseline['median_solve_seconds']-fastest_solve['median_solve_seconds']
        if saved_solve > 0:
            cost = tune_only+fastest_solve['setup_seconds']-baseline['setup_seconds']
            summary['tuning_break_even_repeated_solves_lower_bound_with_retained_tables'] = max(1, math.floor(cost/saved_solve)+1)
        else:
            summary['tuning_break_even_repeated_solves_lower_bound_with_retained_tables'] = None
    return dict(name=name, lattice=kind, A1=list(A), A2=list(B), N=cl.N,
                nup=cl.N//2, k=list(k), irrep=irrep, flip=flip,
                couplings=[1., .2], planning_seconds=planning,
                common_preparation_seconds=common_preparation_seconds,
                common_preparation_variants=common_preparation_variants,
                common_preparation_included_in_exploration=True,
                total_exploration_seconds=exploration,
                candidates=candidates, records=records, summary=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', action='append', choices=list(CASES))
    p.add_argument('--memory-mib', type=int, default=512)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--symbolic-large', action='store_true', help='only plan the known 36/40-site examples; build no engines')
    p.add_argument('--output', default='research/automatic_layout/autolayout_results.json')
    args = p.parse_args()
    if args.symbolic_large:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = dict(description='Symbolic-only preflight, CPU table/table guard, no GPU performance inference',
                    cases=symbolic_large(), process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
        target.write_text(json.dumps(data, indent=2)+'\n')
        print(json.dumps(data), flush=True)
        return
    cases = args.case or list(CASES)
    out = dict(description='CPU symbolic partition exploration; no GPU claims',
               backend='cpu_table_table', timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               platform=platform.platform(), python=sys.version, numpy=np.__version__,
               cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
               omp_threads=os.environ.get('OMP_NUM_THREADS'),
               blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
               memory_guard_bytes=args.memory_mib*2**20,
               tolerance=dict(energy=1e-12, relative_ritz_residual=1e-11),
               caveats=['Both shared kernel code-width variants are explicitly prepared before per-candidate setup timing; preparation is reported and charged separately.',
                        'Tuning setup and measurements are charged separately; one-shot tuning may lose.',
                        'Equal seeds label independent random starting states in different bases.',
                        'Reported residuals verify eigenpairs, not certified lowest-state bounds.',
                        'Reconstructed tuning costs are lower bounds: shared kernel preparation + setup + timed batches + planning, excluding product warmup and bookkeeping.',
                        'Memory guard screens NumPy allocations; peak RSS includes interpreter and earlier cases.'],
               cases=[])
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    for name in cases:
        out['cases'].append(run_case(name, args.memory_mib*2**20, args.seeds))
        out['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
        target.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(output=str(target), summaries={c['name']: c.get('summary') for c in out['cases']})), flush=True)


if __name__ == '__main__':
    main()
