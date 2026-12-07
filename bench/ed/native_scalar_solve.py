"""Matched-basis Lanczos comparison for native single-call scalar orchestration.

Each comparison retains the same engine, basis, coefficients, seed and stopping
tolerances. Initialization/JIT are reported separately. Timing excludes Ritz
vector reconstruction, which is independently checked after each solve.
"""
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
import edc.hubbard.sym as hs
import edc.lattice.clusters as L
from edc.ed.glayout_native import native_matvec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--output', default='research/automatic_layout/native_scalar_results.json')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('positive repeats required')
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    model = cl.heisenberg(1., .2)
    cs = auto.analyze_candidates(model, 12, cl, (0., 0.), 'X0', 1)
    baseline = next(c for c in cs if c['baseline'])
    selected = min((c for c in cs if c['eligible']), key=lambda c:c['estimated_cpu_traffic_bytes'])
    out = dict(model='kagome24 (4,0),(0,2), J1=1 J2=.2, nup12 k0 X0 flip+',
               affinity=sorted(os.sched_getaffinity(0)),
               omp_threads=os.environ.get('OMP_NUM_THREADS'),
               blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
               scope='warm scalar products and complete Lanczos energy iterations; setup/JIT/search and reconstructed-vector check excluded from solve timing',
               energy_tolerance=1e-12, relative_ritz_residual_tolerance=1e-11,
               repeats=args.repeats, layouts=[])
    for name, c in [('default', baseline), ('selected', selected)]:
        start = time.perf_counter()
        e = gl.LayoutEngine(model, 12, cl, (0., 0.), 'X0', 1, parts=c['parts'])
        setup = time.perf_counter()-start
        original = e.matvec
        start = time.perf_counter()
        native = native_matvec(e)
        prep = time.perf_counter()-start
        rng = np.random.default_rng(563)
        x, y = rng.standard_normal(e.dim), np.empty(e.dim)
        original(x,y); reference=y.copy(); native(x,y)
        product_error = float(np.max(np.abs(y-reference)))
        assert product_error < 1e-12
        layout = dict(name=name, parts=e.parts, dimension=e.dim,
                      engine_setup_seconds=setup, native_creation_seconds=prep,
                      product_maximum_absolute_error=product_error,
                      products={}, solves=[])
        for mode, fn in [('original', original), ('native', native)]:
            e.matvec = fn
            layout['products'][mode] = auto.measure_matvec(e, repeats=7, min_sample_seconds=.02)
        signatures = {}
        for repeat in range(args.repeats):
            modes = [('original', original), ('native', native)]
            if repeat % 2:
                modes.reverse()
            for mode, fn in modes:
                e.matvec = fn
                start = time.perf_counter()
                E, iterations, _ = hs.lanczos(e, tol=1e-12, rtol=1e-11,
                                              small=0, seed=42+repeat, maxit=1000)
                seconds = time.perf_counter()-start
                A, B = tuple(e._lanczos['A']), tuple(e._lanczos['B'])
                psi, checked, residual = hs.ground_state_vector(e)
                assert residual < 1e-7
                signature = (E, iterations, A, B, hashlib.sha256(psi.tobytes()).hexdigest())
                signatures[(repeat, mode)] = signature
                row = dict(mode=mode, seed=42+repeat, seconds=seconds, energy=E,
                           iterations=iterations, reconstructed_energy=checked,
                           residual=float(residual), state_sha256=signature[-1])
                layout['solves'].append(row)
                print(json.dumps(dict(layout=name, **row)), flush=True)
        matches = []
        for repeat in range(args.repeats):
            old, new = signatures[(repeat,'original')], signatures[(repeat,'native')]
            assert abs(old[0]-new[0]) < 1e-10
            matches.append(dict(seed=42+repeat, energy_difference=new[0]-old[0],
                                bitwise_energy_iteration_krylov_and_state_match=old==new))
        medians = {mode:float(np.median([s['seconds'] for s in layout['solves'] if s['mode']==mode]))
                   for mode in ('original','native')}
        layout.update(equivalence=matches, median_solve_seconds=medians,
                      native_solve_speedup=medians['original']/medians['native'])
        out['layouts'].append(layout)
        e.matvec = original
    target=Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({r['name']:r['native_solve_speedup'] for r in out['layouts']}),flush=True)


if __name__ == '__main__':
    main()
