#!/usr/bin/env python3
"""Timing of the E-series GPU paths on one torus (default 36d): SubEngine Lanczos with the stored connectivity
(edc.ed.amplitude.SectorState), the amplitude lookup over the whole S_z = 0 space, and the parity sums of
edc.ed.parity.Sweeper (partial WHT; brute force on a small mask subset for the rate and the agreement).  Random masks,
no fit: throughput only, no result of E7.  Nothing is written.

    python bench/ed/parity_throughput.py [A1x,A1y,A2x,A2y=4,-2,-2,4] [SECTOR=gamma] [masks=100000] [brute=2048]
Run from the repository root with PYTHONPATH=src:. on a GPU node."""
import json
import sys
import time

import numpy as np

sys.path[:0] = ['src', '.']
import edc.ed.amplitude as am                                               # noqa: E402
import edc.ed.parity as par                                                 # noqa: E402


def main(argv):
    pos = [a for a in argv if '=' not in a]; opt = dict(a.split('=', 1) for a in argv if '=' in a)
    v = list(map(int, (pos[0] if pos else '4,-2,-2,4').split(','))); sector = pos[1] if len(pos) > 1 else 'gamma'
    nm, nb = int(opt.get('masks', 100000)), int(opt.get('brute', 2048))
    import cupy as cp
    out = dict(torus=v, sector=sector, device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    t0 = time.time(); S = am.SectorState(v[:2], v[2:], sector, 'gpu'); cp.cuda.Device().synchronize()
    out['state'] = dict(dim=S.dim, group_order=S.G, E=S.E, residual=S.residual, lanczos_steps=S.steps, stored_format=S.stored,
                        build_seconds=round(S.build_seconds, 2), solve_seconds=round(S.solve_seconds, 2), total_seconds=round(time.time() - t0, 2))
    W = par.Sweeper(S)
    _, _, _, _, st = W.sweep(); out['amplitudes_only'] = st                   # cfg generation + amp_of + weights, no sums
    rng = np.random.default_rng(1); masks = set()
    while len(masks) < nm:
        d = int(rng.integers(3, 13)); masks.add(sum(1 << int(t) for t in rng.choice(S.N, size=d, replace=False)))
    masks = sorted(masks)
    _, _, _, _, st = W.sweep(masks, marginals=True); st['masks'] = nm; out['partial_wht_signed'] = st
    st['pairs_per_second_net'] = st['mask_configuration_pairs']/max(st['seconds'] - out['amplitudes_only']['seconds'], 1e-9)
    sub = masks[:: max(1, nm//nb)][:nb]
    a, _, _, _, sa = W.sweep(sub, method='wht'); b, _, _, _, sb = W.sweep(sub, method='brute')
    out['brute_subset'] = dict(masks=len(sub), wht=sa, brute=sb, max_abs_difference=float(np.abs(a - b).max()))
    out['pool_gib'] = round(cp.get_default_memory_pool().total_bytes()/2**30, 2)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
