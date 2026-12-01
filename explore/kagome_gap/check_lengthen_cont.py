#!/usr/bin/env python3
"""lengthen.py, third check: on YC4, 5 rings (28 spins) -> 7 rings (40 spins), the continuation of the lengthened state
reaches the energy of a run from scratch in the same sector (host engine).

    check_lengthen_cont.py [D] [out.json]

Sectors S_z = 1 with K = 0 and K = 1 (c = 2).  Source: the schedule below on 5 rings.  Continuation: the same expansion
ladder on the lengthened state, then closing sweeps; reference: the schedule from a random start on 7 rings."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc_dmrg as ed, edc_dmrg_state as st
from lengthen import lengthen
D = int(sys.argv[1]) if len(sys.argv) > 1 else 200; LAD = [1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 0.0, 0.0, 0.0, 0.0]


def run(eng):
    return [eng.sweep(D, al, 1e-6 if al else 1e-9) for al in LAD]


lo, ln = ed.kagome_cylinder(5, 2), ed.kagome_cylinder(7, 2); mo, mn = ed.Model(lo), ed.Model(ln); res = dict(D=D, runs=[])
for K in (0, 1):
    old = ed.DMRG(mo, lo.N//2 + 1, K, seed=0); Eo = run(old)[-1]; eng, info = lengthen(old, mn); E0 = st.energy(eng, info['centre'])[0]
    assert info['centre'] == 0 and info['K'] == K
    Ec = run(eng); zc = st.layer_sz(eng); best = None
    for seed in (0, 1):
        d = ed.DMRG(mn, ln.N//2 + 1, K, seed=seed); Ed = run(d)
        if best is None or Ed[-1] < best[0][-1]:
            best = (Ed, st.layer_sz(d), seed)
    row = dict(K=K, E_source=Eo, cut=info['cut'], E_lengthened=E0, E_continued=Ec, E_direct=best[0], direct_seed=best[2], difference=Ec[-1] - best[0][-1],
               layer_sz_continued=zc, layer_sz_direct=best[1], max_layer_sz_difference=float(np.abs(np.array(zc) - np.array(best[1])).max()),
               max_layer_sz_difference_mirrored=float(np.abs(np.array(zc) - np.array(best[1])[::-1]).max()))
    res['runs'].append(row); print({k: row[k] for k in ('K', 'E_source', 'E_lengthened', 'difference', 'max_layer_sz_difference', 'max_layer_sz_difference_mirrored')}, 'continued', row['E_continued'][-3:], 'direct', row['E_direct'][-3:], flush=True)
if len(sys.argv) > 2:
    json.dump(res, open(sys.argv[2], 'w'), indent=1)
