#!/usr/bin/env python3
"""One decision or one energy bound on a saved relaxation, optionally with a certificate.

  solve_point.py PROBLEM.pkl OUT.json gap DELTA [--gpu] [--cert OUT.npz] [--rho r]
  solve_point.py PROBLEM.pkl OUT.json energy +1|-1 [--gpu] [--cert OUT.npz] [--rho r]
"""
import json
import os
import pickle
import resource
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from gapcert import sdp, certify


def main(argv):
    opt, args = {}, []
    it = iter(argv)
    for a in it:
        if a in ('--cert', '--rho', '--maxit'):
            opt[a[2:]] = next(it)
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
    res = dict(problem=os.path.basename(args[0]), what=args[2], value=args[3], nseen=int(prob.Vred.shape[1]),
               max_block=int(max(b.mr for b in prob.blocks)), gpu='gpu' in opt)
    maxit = int(opt.get('maxit', 150))
    if args[2] == 'gap':
        D = Fraction(args[3])
        rho = float(opt.get('rho', 1e3))
        r = sdp.phase1_ipm(prob, float(D), early=True, rho=rho, margin=1e-4, xp=xp, verbose=True, maxit=maxit)
        res.update(status=r['info']['phasevalue'], dobj=r['t'], pobj=r['pobj'], iters=int(r['iters']),
                   pinf=r['pinf'], dinf=r['dinf'], solve_seconds=r['time'])
        log("Delta=%s: status %s, value %+.4e, pobj %+.4e, pinf %.1e, %d it, %.0f s"
            % (D, res['status'], r['t'], r['pobj'], r['pinf'], r['iters'], r['time']))
        if 'cert' in opt and res['status'] == 'infeasible':
            cert, c, slack, _ = certify.extract(prob, D, log=log, result=r)
            certify.save(cert, opt['cert'])
            res.update(cert=opt['cert'], float_constant=c, float_slack=slack, float_check=bool(c + slack < 0))
    else:
        sigma = int(args[3])
        rho = float(opt.get('rho', 1e2))
        cvec = sdp.energy_vector(prob)
        r = sdp.linear_range(prob, cvec, sigma, rho=rho, gap=1e-5, xp=xp, verbose=True, maxit=maxit)
        res.update(status=r['status'], bound=r['bound'], estimate=r['est'], iters=int(r['it']), pinf=r['pinf'],
                   dinf=r['dinf'], solve_seconds=r['time'])
        log("energy %s: status %s, bound %.9f, estimate %.9f, pinf %.1e, %d it, %.0f s"
            % ('max' if sigma > 0 else 'min', r['status'], r['bound'], r['est'], r['pinf'], r['it'], r['time']))
        if 'cert' in opt:
            cert, c, slack, _ = certify._finish(prob, r, 0, 40, log, time.time(), 'energy', sigma, cvec)
            certify.save(cert, opt['cert'])
            res.update(cert=opt['cert'], float_bound=sigma * (c + slack), float_slack=slack)
    res['total_seconds'] = time.time() - t0
    res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
    if 'gpu' in opt:
        res['gpu_peak_gb'] = xp.get_default_memory_pool().total_bytes() / 1e9
    json.dump(res, open(args[1], 'w'), indent=1)
    log(json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1:])
