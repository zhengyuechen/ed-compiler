#!/usr/bin/env python3
"""Build one relaxation on a kagome torus and report what it pins.

  run_level.py L1 L2 upper SLEVEL VLEVEL JMAX OUTDIR [--save] [--nosolve] [--ed | --edgap] [--rho R] [--gaprho R] [--tol T]
  run_level.py L1 L2 lower SLEVEL WLEVEL XLEVEL JMAX OUTDIR [same options]

upper: lowest S=0 level.  Reports the range of the energy over all points passing the constraints (bounds on
E0) and the smallest Delta at which the vector channel is infeasible (upper bound on the gap).
lower: lowest S=1 level (with an ancilla pair).  Reports the lower bound on E1 and, if XLEVEL is not '-',
the largest Delta at which the singlet channel is infeasible.
A level '-' leaves that operator family out.  --save writes the built problem (for make_cert.py, solve_saved.py,
solve_point.py, pseudo_state.py); --nosolve stops after that.
--ed compares the built problem with exact diagonalisation and --edgap only prints the exact gap (debugging;
nothing from either enters the bounds).
"""
import json
import os
import pickle
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from gapcert.lattice import kagome_torus
from gapcert import relax, sdp, certify


def main(argv):
    flags = [a for a in argv if a.startswith('--')]
    opt = {}
    args = []
    it = iter(argv)
    for a in it:
        if a in ('--cert', '--rho', '--tol', '--gaprho'):
            opt[a[2:]] = next(it)
        elif a.startswith('--'):
            opt[a[2:]] = True
        else:
            args.append(a)
    L1, L2, kind = int(args[0]), int(args[1]), args[2]
    N, bonds = kagome_torus(L1, L2)
    log = lambda *a: print(*a, flush=True)
    t0 = time.time()
    dash = lambda x: '' if x == '-' else x
    if kind == 'upper':
        sl, vl, jm, out = dash(args[3]), dash(args[4]), int(args[5]), args[6]
        tag = 'N%d_upper_S%s_V%s_j%d' % (N, sl, vl or '-', jm)
        prob = relax.build_upper(N, bonds, slevel=sl, vlevel=vl, jmax=jm, sing_rows='all', log=log)
        npt = N
    else:
        sl, wl, xl, jm, out = dash(args[3]), dash(args[4]), dash(args[5]), int(args[6]), args[7]
        tag = 'N%d_lower_S%s_W%s_X%s_j%d' % (N, sl, wl or '-', xl or '-', jm)
        prob = relax.build_lower(N, bonds, slevel=sl, wlevel=wl, xlevel=xl, jmax=jm, sing_rows='all', log=log)
        npt = N + 2
    os.makedirs(out, exist_ok=True)
    res = dict(tag=tag, N=N, kind=kind, args=args, nvar=int(prob.ms.nvar), nfree=int(prob.Z.shape[1]),
               nops={k: int(v.nops) for k, v in prob.opsets.items()},
               norbits={k: int(len(v.reps)) for k, v in prob.opsets.items()})
    sdp.prepare(prob, log=log)
    res.update(nseen=int(prob.Vred.shape[1]), max_block=int(max(b.mr for b in prob.blocks)),
               nblocks=int(sum(1 for b in prob.blocks if b.mr)), build_seconds=time.time() - t0)
    exact = None
    if 'ed' in opt:
        from gapcert import ed_ref
        e0, e1, gap = ed_ref.gap(N, bonds)
        st = (ed_ref.singlet_ground(N, bonds) if kind == 'upper' else ed_ref.triplet_ground_with_ancillas(N, bonds))[1]
        mtrue = np.array([st.dimers(prob.ms.rep_pairs(v), npt) for v in range(prob.ms.nvar)])
        prob.mtrue = mtrue
        r_eq, dev, vals = sdp.check_true(prob, mtrue, gap + (-1e-6 if kind == 'upper' else 1e-6), log=log)
        exact = dict(E0=e0, E1=e1, gap=gap, true_state_eq_residual=float(r_eq),
                     true_state_min_block_eig=float(min(v for _, v, _ in vals)))
        if any(b.kind == 'target' for b in prob.blocks):
            exact['bound_with_exact_correlations'] = float(sdp.ritz_with_state(prob, mtrue))
        log("  ED (debug): E0 %.9f E1 %.9f gap %.9f" % (e0, e1, gap))
        res['ed_debug'] = exact
    elif 'edgap' in opt:
        from gapcert import ed_ref
        e0, e1, gap = ed_ref.gap(N, bonds)
        log("  ED (debug): E0 %.9f E1 %.9f gap %.9f" % (e0, e1, gap))
        res['ed_debug'] = dict(E0=e0, E1=e1, gap=gap)
    if 'save' in opt:
        fam_full = prob.fam
        prob.fam = {k: (None, v[1], v[2]) for k, v in prob.fam.items()}
        prob.args = argv
        pickle.dump(prob, open(os.path.join(out, tag + '.pkl'), 'wb'), protocol=4)
        prob.fam = fam_full
        log("  saved %s" % os.path.join(out, tag + '.pkl'))
    if 'nosolve' in opt:
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
        res['peak_rss_children_gb'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
        json.dump(res, open(os.path.join(out, tag + '.build.json'), 'w'), indent=1)
        log(json.dumps(res))
        return
    rho = float(opt.get('rho', 1e2))
    cvec = sdp.energy_vector(prob)
    lo = sdp.linear_range(prob, cvec, -1, rho=rho, gap=1e-6)
    hi = sdp.linear_range(prob, cvec, +1, rho=rho, gap=1e-6)
    log("  energy of any point passing the constraints: [%.9f, %.9f]  (%s/%s, pinf %.1e/%.1e)"
        % (lo['bound'], hi['bound'], lo['status'], hi['status'], lo['pinf'], hi['pinf']))
    res.update(E_min=lo['bound'], E_max=hi['bound'], E_status=[lo['status'], hi['status']],
               E_seconds=lo['time'] + hi['time'])
    if any(b.kind == 'target' for b in prob.blocks):
        grho = float(opt.get('gaprho', 1e3))
        tol = float(opt.get('tol', 5e-4))
        if kind == 'upper':
            a, b = 0.0, 3.0
        else:
            a, b = -3.0, 1.0
        blo, bhi, hist = sdp.bisect(prob, a, b, kind, tol=tol, log=log, rho=grho, margin=1e-4, tneg=-1e-4)
        res.update(gap_bracket=[blo, bhi], gap_bound=(bhi if kind == 'upper' else blo),
                   gap_seconds=sum(h[2] for h in hist))
        log("  %s bound on the gap from this relaxation: %.5f" % (kind, res['gap_bound']))
    res['total_seconds'] = time.time() - t0
    res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
    res['peak_rss_children_gb'] = kids
    json.dump(res, open(os.path.join(out, tag + '.json'), 'w'), indent=1)
    log(json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1:])
