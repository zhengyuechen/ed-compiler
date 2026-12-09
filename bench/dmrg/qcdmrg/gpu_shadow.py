#!/usr/bin/env python3
"""Every GPU operation of edc.qcdmrg against the CPU one along a CPU trajectory: the sweeps follow the CPU engine (CPU
Davidson, CPU split), and at every step the GPU environments (grown from the GPU ones of the previous step), the diagonal,
the matvec on theta and on a random vector, and White's Delta rho (both sides) are compared with the CPU results.  Prints
the relative difference of each at every step where one exceeds --report, and the largest of each per sweep.

    python bench/dmrg/qcdmrg/gpu_shadow.py [--model k24|k20] [--penalty 0] [--start det|random] [--report 1e-13]
"""
import argparse
import json

import numpy as np

from edc.qcdmrg.bond import SplitLayout
from edc.qcdmrg.engine import QCDMRG, davidson
from edc.qcdmrg.gpu import QCDMRGGPU, davidson_dev

from davidson_trace import synthetic, lowest_det


def rel(a, b):
    s = max(float(np.max(np.abs(b))) if np.size(b) else 0.0, 1e-300)
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))/s if np.size(a) else 0.0


class Shadow(QCDMRGGPU):
    def compare_split(self, p, to_right, Lc, Rc, Lg, Rg, vec=None):
        th, x = self._theta(p)
        if vec is not None:
            x = vec
        x = x/np.linalg.norm(x)
        sl = SplitLayout(th, self.space.full(p+1))
        A = self._pack(th, x, sl)
        U, S, VT = np.zeros(sl.usize), np.zeros(sl.ssize), np.zeros(sl.vsize)
        self._svd(sl.rows[sl.present], sl.cols[sl.present], sl.aoff, A, sl.uoff, U, sl.soff, S, sl.voff, VT)
        phioff, phik, phi = self._phi(sl, U, S, VT, to_right)
        c = QCDMRG._delta_rho(self, p, th, sl, phioff, phik, phi, Lc if to_right else Rc, to_right)
        g = self._delta_rho(p, th, sl, phioff, phik, phi, Lg if to_right else Rg, to_right)
        same = np.array_equal(c[0], g[0]) and np.array_equal(c[1], g[1])
        n = len(c[2]) if not len(c[0]) else int(c[1][-1] + (sl.rows if to_right else sl.cols)[c[0][-1]]**2)
        return (rel(g[2][:n], c[2][:n]) if same else float('inf')), rel(g[3], c[3]) if same else float('inf')

    follow_gpu = False
    gpu_split = False

    def shadow_sweep(self, M, alpha, rows, report, tol=1e-12):
        K = self.K
        Lc = [self._left0()]; Lg = [self._gleft0()]
        if self.R is None:
            self.R = [None]*(K+1); self.R[K] = self._rightK(self.mpo)
            for p in range(K-1, 0, -1):
                self.R[p] = self.grow_right(self.R[p+1], p)
            self.Rg = [None]*(K+1); self.Rg[K] = self._grightK()
            for p in range(K-1, 0, -1):
                self.Rg[p] = self.ggrow_right(self.Rg[p+1], p)
        rng = np.random.default_rng(len(rows))
        self._diag = []
        E = None
        for direction, ps in (('L->R', range(K-1)), ('R->L', range(K-2, -1, -1))):
            if direction == 'R->L':
                self.R = [None]*(K+1); self.R[K] = self._rightK(self.mpo)
                self.Rg = [None]*(K+1); self.Rg[K] = self._grightK()
            for p in ps:
                Lcp, Rcp, Lgp, Rgp = Lc[p], self.R[p+2], Lg[p], self.Rg[p+2]
                d = dict(sweep=len(self.log), dir=direction, p=p)
                d['L'] = rel(Lgp.to_cpu(), Lcp.data); d['R'] = rel(Rgp.to_cpu(), Rcp.data)
                th, x = self._theta(p)
                apply, diag = self._operator(p, th, Lcp, Rcp)
                op = self._goperator(p, th, Lgp, Rgp)
                d['diag'] = rel(op.to_cpu(op.diag), diag)
                v = rng.standard_normal(th.size)
                d['apply'] = max(rel(op.to_cpu(op.apply(op.to_row(w))), apply(w)) for w in (x, v))
                d['dr'], d['tr'] = self.compare_split(p, direction == 'L->R', Lcp, Rcp, Lgp, Rgp)
                d['n'] = int(th.size); d['dims'] = [int(self.bonds[c].dims.sum()) for c in (p, p+1, p+2)]
                E, vv, it, rn = davidson(apply, diag, x, tol=tol, maxit=1000)
                Eg, vg, itg, rng_ = davidson_dev(op.apply, op.diag, op.to_row(x), tol=tol, maxit=1000)
                vg = op.to_cpu(vg)
                d['E_cpu'], d['E_gpu'], d['its'], d['its_gpu'] = float(E), float(Eg), int(it), int(itg)
                d['dE'] = abs(Eg - E); d['overlap'] = 1.0 - abs(float(np.dot(vv, vg)))
                for tag, (Ev, w) in (('cpu', (E, vv)), ('gpu', (Eg, vg))):   # both vectors through the CPU matvec
                    hw = apply(w); nn = float(np.dot(w, w)); rq = float(np.dot(w, hw))/nn
                    d['rq_' + tag] = rq; d['rq_diff_' + tag] = rq - float(Ev)
                    d['res_' + tag] = float(np.linalg.norm(hw - rq*w))/np.sqrt(nn); d['norm_' + tag] = nn
                if self.follow_gpu:
                    E, vv = Eg, vg
                d['dr_v'], d['tr_v'] = self.compare_split(p, direction == 'L->R', Lcp, Rcp, Lgp, Rgp, vec=vv)
                if self.gpu_split:                                      # White's correction from the GPU environments
                    QCDMRG._split(self, p, th, vv, M, 1e-14, direction == 'L->R', 0.0, alpha, Lgp if direction == 'L->R' else Rgp)
                else:
                    QCDMRG._split(self, p, th, vv, M, 1e-14, direction == 'L->R', 0.0, alpha, Lcp if direction == 'L->R' else Rcp)
                if direction == 'L->R':
                    Lc.append(self.grow_left(Lcp, p)); Lg.append(self.ggrow_left(Lgp, p))
                else:
                    self.R[p+1] = self.grow_right(Rcp, p+1); self.Rg[p+1] = self.ggrow_right(Rgp, p+1)
                rows.append(d)
                worst = max(d[k] for k in ('L', 'R', 'diag', 'apply', 'dr', 'tr', 'dE', 'dr_v', 'tr_v'))
                if worst > report:
                    print(f"  sweep {d['sweep']} {direction} p {p}: n {d['n']} dims {d['dims']} | L {d['L']:.1e} R {d['R']:.1e} "
                          f"diag {d['diag']:.1e} matvec {d['apply']:.1e} Delta rho {d['dr']:.1e} traces {d['tr']:.1e} Delta rho(v) "
                          f"{d['dr_v']:.1e} traces(v) {d['tr_v']:.1e} | Davidson CPU "
                          f"{d['E_cpu']:.15f} ({d['its']} its) GPU {d['E_gpu']:.15f} ({d['its_gpu']} its) |dE| {d['dE']:.1e} "
                          f"1-|<v_CPU|v_GPU>| {d['overlap']:.1e} | CPU matvec: RQ - E_reported CPU {d['rq_diff_cpu']:+.1e} GPU "
                          f"{d['rq_diff_gpu']:+.1e}, residual CPU {d['res_cpu']:.1e} GPU {d['res_gpu']:.1e}, |v|^2 GPU "
                          f"{d['norm_gpu']:.15f}",
                          flush=True)
        self.log.append(dict(E=E))
        return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='k24', choices=['k24', 'k20'])
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--start', default='det', choices=['det', 'random'])
    ap.add_argument('--report', type=float, default=1e-13)
    ap.add_argument('--follow-gpu', action='store_true', help='advance with the GPU Davidson vector')
    ap.add_argument('--gpu-split', action='store_true', help="White's correction of the split from the GPU environments")
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    seed, K, s = (22, 24, (4, 2)) if a.model == 'k24' else (21, 20, (5, 3))
    model = synthetic(seed, (4, 2, 2), K)
    det, q = lowest_det(model, *s)
    eng = Shadow(model, s[0], s[1], q, penalty=a.penalty, seed=7)
    if a.start == 'det':
        eng.init_determinants([det])
    else:
        eng.init_random(M=2)
    eng.R = None
    eng.follow_gpu, eng.gpu_split = a.follow_gpu, a.gpu_split
    rows = []
    for M, alpha in ((64, 1e-3), (64, 1e-3), (64, 0.0), (64, 0.0)):
        E = eng.shadow_sweep(M, alpha, rows, a.report)
        sw = [r for r in rows if r['sweep'] == len(eng.log) - 1]
        print(f'sweep {len(eng.log)-1} (alpha {alpha:.0e}): E {E:.15f}; largest relative differences: ' +
              ', '.join(f'{k} {max(r[k] for r in sw):.1e}' for k in ('L', 'R', 'diag', 'apply', 'dr', 'tr', 'dr_v', 'tr_v', 'dE', 'overlap')), flush=True)
    eng._check_dev()
    if a.json:
        json.dump(dict(model=a.model, penalty=a.penalty, start=a.start, rows=rows), open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
