"""Measure exact payload counts, not multi-GPU runtime, on actual ED layouts."""
import argparse
import json
import os
import sys
import time
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np
import edc.lattice.clusters as L
import edc.hubbard.sym as hs
from edc.ed.glayout import LayoutEngine
from edc.ed.layout_shards import SpectatorShardPlan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='research/automatic_layout/shards_results.json')
    p.add_argument('--small', action='store_true')
    args = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cases = [('kagome18', 'kagome', (3, 0), (0, 2)),
             ('square16', 'square', (4, 0), (0, 4)),
             ('triangular18', 'triangular', (3, 0), (0, 6))]
    if not args.small:
        cases += [('kagome24', 'kagome', (2, 2), (-2, 2)),
                  ('square20', 'square', (4, 2), (-2, 4))]
    rows = []
    rng = np.random.default_rng(20261123)
    for label, kind, a, b in cases:
        cl = L.LatticeCluster(kind, a, b)
        m = cl.heisenberg(1.0, .2)
        k, ir, fl, pops, _ = hs.sectors(cl, cl.N//2, cl.N-cl.N//2)[0]
        e = LayoutEngine(m, cl.N//2, cl, k, ir, fl, point_ops=pops)
        x = rng.standard_normal(e.dim).astype(e.dtype)
        if not e.real:
            x += 1j*rng.standard_normal(e.dim)
        ref = np.empty_like(x)
        e.matvec(x, ref)
        for ranks in (2, 4):
            for col in ('contiguous', 'balanced'):
                for ownership in ('contiguous', 'balanced-greedy'):
                    t0 = time.perf_counter()
                    plan = SpectatorShardPlan(e, ranks, col, ownership)
                    setup = time.perf_counter()-t0
                    y = plan.apply(x)
                    err = float(np.max(np.abs(y-ref)))
                    assert err < 2e-12
                    row = dict(case=label, N=cl.N, parts=e.parts, setup_seconds=setup,
                               relative_product_error=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                               maximum_absolute_error=err, **plan.report())
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k not in ('parts',)}), flush=True)
                    with open(args.output, 'w') as f:
                        json.dump({'base_commit': '18e054fea7d784183d3ea4b6be416b715d298d8f',
                                   'scope': 'exact small-system communication model; single-process CPU correctness',
                                   'results': rows}, f, indent=2)


if __name__ == '__main__':
    main()
