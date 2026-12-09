#!/usr/bin/env python3
"""Davidson behaviour of every two-site step of an edc.qcdmrg run (CPU engine): theta size, bond dimensions, iterations,
final residual and the two lowest Ritz values of every step; for the steps that need many iterations also the exact three
lowest eigenvalues of H_eff (scipy eigsh, the gap lambda_1 - lambda_0), and the same solve again from the same start
without the preconditioner and with a larger subspace (maxsub 48, keep 8), with their residual curves.

    python bench/dmrg/qcdmrg/davidson_trace.py [--model k24|k20] [--maxit 400] [--slow 100] [--deep 12] [--json out.json]

The models are the synthetic medium ones of tests/test_qcdmrg_gpu.py (4x2x2 grid, K = 24 sector (4, 2) or K = 20 sector
(5, 3), started from the determinant of the lowest orbitals), schedule [(64, 2, 1e-3), (64, 2, 0)], Davidson tol 1e-12.
"""
import argparse
import json
import time

import numpy as np
import scipy.sparse.linalg as sla

from edc.qcdmrg.model import Model
from edc.qcdmrg.engine import QCDMRG, davidson


def synthetic(seed, shape, K):
    rng = np.random.default_rng(seed)
    Nc = int(np.prod(shape))
    kp = rng.integers(0, Nc, size=K)
    f = rng.uniform(0.3, 1.0, size=K)
    eps = np.sort(rng.uniform(-1.0, 1.0, size=K))
    return Model(eps, f, kp, shape, U=2.0, cells=Nc, ecore=-0.7)


def lowest_det(model, nu, nd):
    o = np.argsort(model.eps, kind='stable')
    up, dn = sorted(o[:nu].tolist()), sorted(o[:nd].tolist())
    k = 0
    for x in up + dn:
        k = int(model.mom.add[k, model.kp[x]])
    return (up, dn), k


def thin(h, n=40):
    """A residual curve thinned to about n points (index, value)."""
    idx = np.unique(np.round(np.geomspace(1, len(h), min(n, len(h)))).astype(int) - 1) if len(h) else []
    return [(int(i), float(h[i])) for i in idx]


class Traced(QCDMRG):
    def __init__(self, *a, slow=100, deep=12, gap_sweeps=0, **kw):
        super().__init__(*a, **kw)
        self.rec, self.slow, self.deep, self.gap_sweeps = [], slow, deep, gap_sweeps
        self.jitter, self.jrng = 0.0, np.random.default_rng(123)
        self.ndeep = 0

    def _solve(self, p, L, R, tol, maxit):
        th, x = self._theta(p)
        apply, diag = self._operator(p, th, L, R)
        if self.jitter > 0.0:                                         # rounding-size change of the start vector
            x = x + self.jitter*np.linalg.norm(x)*self.jrng.standard_normal(x.size)/np.sqrt(x.size)
        info = {}
        t0 = time.time()
        E, v, it, rn = davidson(apply, diag, x, tol=tol, maxit=maxit, info=info)
        dt = time.time() - t0
        self._check()
        self._res = max(self._res, rn); self._its = max(self._its, it)
        b = self.bonds
        r = dict(step=len(self.rec), sweep=len(self.log), p=p, n=int(th.size),
                 dims=[int(b[p].dims.sum()), int(b[p+1].dims.sum()), int(b[p+2].dims.sum())],
                 labels=[int(b[p].n), int(b[p+1].n), int(b[p+2].n)], its=int(it), res=float(rn), E=float(E),
                 ritz=info.get('ritz'), seconds=dt, hist=thin(info.get('res', [])))
        if len(self.log) < self.gap_sweeps and th.size > 3:           # exact gap of every step of the first sweeps
            if th.size <= 400:
                Hd = np.empty((th.size, th.size))
                for i in range(th.size):
                    e = np.zeros(th.size); e[i] = 1.0; Hd[:, i] = apply(e)
                w = np.linalg.eigvalsh(0.5*(Hd + Hd.T))[:3]
            else:
                op = sla.LinearOperator((th.size, th.size), matvec=apply, dtype=np.float64)
                w = np.sort(sla.eigsh(op, k=3, which='SA', tol=1e-14, maxiter=50000, return_eigenvectors=False))
            r['exact'] = [float(z) for z in w]
            r['gap'] = float(w[1] - w[0])
        if it >= self.slow and self.ndeep < self.deep and th.size > 64:
            self.ndeep += 1
            op = sla.LinearOperator((th.size, th.size), matvec=apply, dtype=np.float64)
            w = sla.eigsh(op, k=min(3, th.size-2), which='SA', tol=1e-13, v0=x if np.linalg.norm(x) > 0 else None,
                          maxiter=20000, return_eigenvectors=False)
            w = np.sort(w)
            r['exact'] = [float(z) for z in w]
            r['gap'] = float(w[1] - w[0])
            d = np.asarray(diag)
            r['diag_spread'] = [float(d.min()), float(np.median(d)), float(d.max())]
            for tag, kw in (('no_precond', dict(precond=False)), ('maxsub48', dict(maxsub=48, keep=8)),
                            ('long', dict())):
                inf = {}
                E2, _, it2, rn2 = davidson(apply, diag, x, tol=tol, maxit=5000, info=inf, **kw)
                r[tag] = dict(its=int(it2), res=float(rn2), E=float(E2), hist=thin(inf['res']))
        self.rec.append(r)
        return th, v, E, it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='k24', choices=['k24', 'k20'])
    ap.add_argument('--maxit', type=int, default=400)
    ap.add_argument('--slow', type=int, default=100)
    ap.add_argument('--deep', type=int, default=12)
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--multiplet', type=float, default=1e-8)
    ap.add_argument('--gap-sweeps', type=int, default=0, help='exact gap of H_eff at every step of the first sweeps')
    ap.add_argument('--tol', type=float, default=1e-12)
    ap.add_argument('--jitter', type=float, default=0.0, help='relative random change of every Davidson start vector')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    seed, K, s = (22, 24, (4, 2)) if a.model == 'k24' else (21, 20, (5, 3))
    model = synthetic(seed, (4, 2, 2), K)
    det, q = lowest_det(model, *s)
    eng = Traced(model, s[0], s[1], q, penalty=a.penalty, seed=7, slow=a.slow, deep=a.deep, multiplet=a.multiplet,
                 gap_sweeps=a.gap_sweeps)
    eng.jitter = a.jitter
    eng.init_determinants([det])
    t0 = time.time()
    eng.run([(64, 2, 1e-3), (64, 2, 0.0)], etol=0.0, tol=a.tol, maxit=a.maxit)
    print(f'model {a.model} sector {s} q {q} penalty {a.penalty} maxit {a.maxit}: E {eng.log[-1]["E"]:.15f} '
          f'({time.time()-t0:.1f} s)')
    for i, row in enumerate(eng.log):
        print(f'sweep {i}: M {row["M"]} alpha {row["alpha"]:.0e} E {row["E"]:.15f} max residual {row["res"]:.1e} '
              f'max iterations {row["its"]}; smallest relative gap at the M boundary {row["cut_gap_min"]:.1e}, splits '
              f'with gap < 1e-8: {row["cut_gap_small"]}')
    print('steps with the most iterations:')
    for r in sorted(eng.rec, key=lambda r: -r['its'])[:15]:
        line = (f'  sweep {r["sweep"]} step {r["step"]} p {r["p"]}: n {r["n"]}, bond dims {r["dims"]}, labels '
                f'{r["labels"]}, its {r["its"]}, residual {r["res"]:.1e}, Ritz {r["ritz"]}')
        if 'long' in r:
            line += (f'\n      exact lowest {r["exact"]}, gap {r["gap"]:.3e}; diag min/median/max {r["diag_spread"]}'
                     f'\n      again with maxit 5000: its {r["long"]["its"]} residual {r["long"]["res"]:.1e}; '
                     f'no preconditioner: its {r["no_precond"]["its"]} residual {r["no_precond"]["res"]:.1e}; '
                     f'maxsub 48: its {r["maxsub48"]["its"]} residual {r["maxsub48"]["res"]:.1e}'
                     f'\n      residual curve (iteration, norm): {r["long"]["hist"][::4]}')
        print(line, flush=True)
    gs = [r for r in eng.rec if 'gap' in r and r['sweep'] < a.gap_sweeps]
    if gs:
        print(f'exact gap lambda_1 - lambda_0 of H_eff, sweeps < {a.gap_sweeps} ({len(gs)} steps), smallest ten:')
        for r in sorted(gs, key=lambda r: r['gap'])[:10]:
            print(f'  sweep {r["sweep"]} step {r["step"]} p {r["p"]}: n {r["n"]}, bond dims {r["dims"]}, labels {r["labels"]}, '
                  f'gap {r["gap"]:.3e}, lowest {r["exact"]}, its {r["its"]}', flush=True)
    its = np.array([r['its'] for r in eng.rec])
    print(f'iterations over {len(its)} steps: median {np.median(its):.0f}, 90% {np.percentile(its, 90):.0f}, max '
          f'{its.max()}, at the cap {int(np.sum(its >= a.maxit))}')
    if a.json:
        json.dump(dict(model=a.model, sector=s, q=q, penalty=a.penalty, maxit=a.maxit, log=[{k: v for k, v in row.items()
                       if k in ('M', 'alpha', 'E', 'res', 'its', 'D', 'disc', 'cut_gap_min', 'cut_gap_small')} for row in eng.log], steps=eng.rec),
                  open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
