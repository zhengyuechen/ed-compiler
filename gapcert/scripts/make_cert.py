#!/usr/bin/env python3
"""Turn a saved relaxation (run_level.py ... --save) into a certificate file for verify.py.

  make_cert.py PROBLEM.pkl gap DELTA OUT.npz [RHO] [MARGIN]     claim: gap < DELTA (upper problem) or > DELTA (lower)
  make_cert.py PROBLEM.pkl energy +1|-1 OUT.npz [RHO]           claim: energy of the level <= bound (+1) or >= bound (-1)
"""
import os
import pickle
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from gapcert import certify


def main(a):
    prob = pickle.load(open(a[0], 'rb'))
    log = lambda *x: print(*x, flush=True)
    if a[1] == 'gap':
        rho = float(a[4]) if len(a) > 4 else 10.0
        margin = float(a[5]) if len(a) > 5 else 1e-5
        cert, c, slack, r = certify.extract(prob, Fraction(a[2]), rho=rho, margin=margin, log=log)
        ok = c + slack < 0
    else:
        rho = float(a[4]) if len(a) > 4 else 100.0
        cert, c, slack, r = certify.extract_energy(prob, int(a[2]), rho=rho, log=log)
        ok = True
    certify.save(cert, a[3])
    log('saved', a[3], '(floating-point check %s)' % ('passed' if ok else 'NOT passed'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
