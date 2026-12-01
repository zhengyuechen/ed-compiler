#!/usr/bin/env python3
"""Solve a saved relaxation: energy range and (if it has a target family) the gap bound by bisection.

  solve_saved.py PROBLEM.pkl OUT.json [--gpu] [--lo a --hi b] [--tol t] [--rho r] [--gaprho r] [--noenergy]
"""
import json
import os
import pickle
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from gapcert import sdp


def main(argv):
    opt, args = {}, []
    it = iter(argv)
    for a in it:
        if a in ('--lo', '--hi', '--tol', '--rho', '--gaprho'):
            opt[a[2:]] = float(next(it))
        elif a.startswith('--'):
            opt[a[2:]] = True
        else:
            args.append(a)
    log = lambda *a: print(*a, flush=True)
    t0 = time.time()
    prob = pickle.load(open(args[0], 'rb'))
    xp = np
    if 'gpu' in opt:
        import cupy
        xp = cupy
    res = dict(problem=os.path.basename(args[0]), nseen=int(prob.Vred.shape[1]),
               max_block=int(max(b.mr for b in prob.blocks)), gpu='gpu' in opt, load_seconds=time.time() - t0)
    log(res)
    if 'noenergy' not in opt:
        cvec = sdp.energy_vector(prob)
        lo = sdp.linear_range(prob, cvec, -1, rho=opt.get('rho', 1e2), gap=1e-6, xp=xp, verbose='verbose' in opt)
        hi = sdp.linear_range(prob, cvec, +1, rho=opt.get('rho', 1e2), gap=1e-6, xp=xp, verbose='verbose' in opt)
        log("  energy of any point passing the constraints: [%.9f, %.9f]  (%s/%s, pinf %.1e/%.1e, %.0f s)"
            % (lo['bound'], hi['bound'], lo['status'], hi['status'], lo['pinf'], hi['pinf'], lo['time'] + hi['time']))
        res.update(E_min=lo['bound'], E_max=hi['bound'], E_status=[lo['status'], hi['status']],
                   E_seconds=lo['time'] + hi['time'], E_iters=[lo['it'], hi['it']])
        json.dump(res, open(args[1], 'w'), indent=1)
    if any(b.kind == 'target' for b in prob.blocks):
        kind = prob.kind
        a, b = opt.get('lo', 0.0 if kind == 'upper' else -3.0), opt.get('hi', 3.0 if kind == 'upper' else 1.0)
        blo, bhi, hist = sdp.bisect(prob, a, b, kind, tol=opt.get('tol', 2e-3), log=log, rho=opt.get('gaprho', 1e3),
                                    margin=1e-4, tneg=-1e-4, xp=xp)
        res.update(gap_bracket=[blo, bhi], gap_bound=(bhi if kind == 'upper' else blo),
                   gap_seconds=sum(h[2] for h in hist), gap_history=[list(map(str, h)) for h in hist])
        log("  %s bound on the gap from this relaxation: %.5f" % (kind, res['gap_bound']))
    res['total_seconds'] = time.time() - t0
    res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
    json.dump(res, open(args[1], 'w'), indent=1)
    log(json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1:])
