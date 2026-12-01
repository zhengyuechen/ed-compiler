#!/usr/bin/env python3
"""A point that passes every constraint of a saved relaxation at a given Delta (an explicit set of dimer
correlators), written to JSON; if the saved problem carries exact correlators (run_level.py --ed, debug),
the two are compared.

  pseudo_state.py PROBLEM.pkl DELTA OUT.json [--gpu]
"""
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from gapcert import sdp


def main(a):
    prob = pickle.load(open(a[0], 'rb'))
    D = float(a[1])
    xp = np
    if '--gpu' in a:
        import cupy
        xp = cupy
    r = sdp.phase1_ipm(prob, D, early=False, rho=None, maxit=80, xp=xp)
    m = prob.m0 + prob.Z @ r['u']
    vals = sdp.block_values(prob, r['u'], D)
    ms, N = prob.ms, prob.N
    adj = np.full((N, N), 99)
    for i in range(N):
        adj[i, i] = 0
    for i, j in prob.bonds:
        adj[i, j] = adj[j, i] = 1
    for k in range(N):
        adj = np.minimum(adj, adj[:, [k]] + adj[[k], :])
    cvec = sdp.energy_vector(prob)
    out = dict(problem=[str(x) for x in getattr(prob, 'args', [])], Delta=D, status=r['info']['phasevalue'],
               slack_of_target_blocks=float(r['t']),
               equality_residual=float(np.abs(prob.E @ m).max()),
               smallest_block_eigenvalue=float(min(v for _, v, _ in vals)),
               energy=float(cvec @ m), pairs=[])
    mt = getattr(prob, 'mtrue', None)
    if mt is not None:
        out['energy_exact_debug'] = float(cvec @ mt)
    for v in range(ms.nvar):
        if ms.rep_ndim[v] != 1:
            continue
        (i, j), = ms.rep_pairs(v)
        d = dict(pair=[i, j], dimer_sets_in_orbit=int(ms.orbit_size[v]), value=float(m[v]),
                 graph_distance=(int(adj[i, j]) if max(i, j) < N else 'ancilla'))
        if mt is not None:
            d['exact_debug'] = float(mt[v])
        out['pairs'].append(d)
    if mt is not None:
        dev = {}
        for j in range(1, ms.jmax + 1):
            s = ms.rep_ndim == j
            dev[str(j)] = dict(count=int(s.sum()), max_abs_dev=float(np.abs(m - mt)[s].max()),
                               rms_dev=float(np.sqrt(((m - mt)[s] ** 2).mean())), max_abs_exact=float(np.abs(mt[s]).max()))
        out['deviation_from_exact_by_number_of_dimers_debug'] = dev
    out['correlators'] = [float(x) for x in m]
    json.dump(out, open(a[2], 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'correlators'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
