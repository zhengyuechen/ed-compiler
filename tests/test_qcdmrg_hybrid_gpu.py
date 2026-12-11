#!/usr/bin/env python3
"""The hybrid-space cylinder (edc.qcdmrg.hybrid.HybridHubbardCylinder) on the GPU engine (QCDMRGGPU) against the CPU
engine, the device measurements against the host ones, and the driver bench/dmrg/qcdmrg/run_cylinder.py --basis hybrid
on the GPU against the CPU.  Runs on a GPU node.

Gate g8, 3x4 (Lx = 3, Ly = 4), open and pbc_x, theta_y in {0, 0.37 pi, pi}: t = 1, t' = -0.25, t'' = 0.1, U = 6 and a
random column potential eps_col (so every term of the hybrid MPO is on), sector (n_up, n_down, k_y) = (6, 5, 1), order
snake (open) and col (pbc_x).  From the same MPS three engines run the schedule M = 64 (alpha 1e-3, 1e-3, 0) then M = 128
(alpha 1e-3, 0, 0) one sweep at a time: QCDMRG (host), QCDMRGGPU fold=True, QCDMRGGPU fold=False.
  - every sweep |E_GPU - E_CPU| < 1e-10, the discarded weight and disc_sum < 1e-12, the same bonds;
  - every sweep |E(fold) - E(no fold)| < 1e-10 (bit for bit reported); the fold tables are mpo.adj / mpo.eta and fewer
    channels are grown than there are;
  - at the end Delta_1, Delta_2, <H> and <S^2> (device expect) against the CPU engine < 1e-10, and QCDMRGGPU.expect of H
    and S^2 on the device against the host contraction < 1e-10;
  - edc.qcdmrg.obs with norm_envs(device=True) against norm_envs(device=False) on the GPU engine's MPS: density,
    rung_density, hybrid_green, hybrid_kinetic_current (k', I_y), the column-summed hybrid_column_corr (density and
    spin) and hybrid_pair_matrix over every x and y bond: < 1e-9;
  - _Device.axpy: every call made by the device column correlations and pair matrix is checked against the same
    operation on the host copies (GEnv.to_cpu): < 1e-12 relative, and the two device stacks (GEnv.st) are the same.
Gate driver, run_cylinder.py --basis hybrid on 4x3 open, theta_y = 0.37 pi, (5, 5, k_y 0), smoke ladder (M = 64, 256),
column pinning lambda 4 released after M = 64, S^2 penalty 0.1 released for the last stage, --measure-full, once with
--engine gpu and once with --engine cpu: both complete; on the GPU the pin release record has the MPO equal to a fresh
unpinned one and |H_after - (H_before - field)| < 1e-9 (the device copies of the pinned MPO are dropped: the sweeps
after the release use the new MPO); H_before, H_after, every stage's E_dav, H and <S^2>, k' and I_y within 1e-8 of the
CPU run and the arrays of full_M256.npz within 1e-7.  (These two tolerances are looser than g8 because the two runs
are compared after many sweeps with Davidson tol 1e-10 and stage decisions in between; g8 is the sweep-by-sweep check.)

    python tests/test_qcdmrg_hybrid_gpu.py [--gate g8|driver|all] [--json FILE]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edc.qcdmrg.hybrid import HybridHubbardCylinder
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg import obs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DRIVER = os.path.join(ROOT, 'bench', 'dmrg', 'qcdmrg', 'run_cylinder.py')
FAIL, RESULTS = [], []
SCHED8 = [(64, 1, 1e-3), (64, 1, 1e-3), (64, 1, 0.0), (128, 1, 1e-3), (128, 1, 0.0), (128, 1, 0.0)]
NU, ND, KY = 6, 5, 1


def check(name, value, tol, **extra):
    ok = bool(np.isfinite(value) and value < tol)
    print(f'  {"PASS" if ok else "FAIL"} {name}: {value:.3e} (< {tol:.0e})', flush=True)
    RESULTS.append(dict(name=name, value=float(value), tol=tol, ok=ok, **extra))
    if not ok:
        FAIL.append((name, float(value)))
    return ok


def note(name, **kw):
    print(f'  {name}: ' + ', '.join(f'{k} {v}' for k, v in kw.items()), flush=True)
    RESULTS.append(dict(name=name, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in kw.items()}))


def gpu_engine():
    from edc.qcdmrg.gpu import QCDMRGGPU
    return QCDMRGGPU


def copy_state(src, dst):
    dst.bonds, dst.lays, dst.T = list(src.bonds), list(src.lays), [t.copy() for t in src.T]
    dst.center = 0
    dst.invalidate()


def model_g8(pbc_x, theta):
    eps = np.random.default_rng(17).uniform(-0.2, 0.2, 3)
    return HybridHubbardCylinder(3, 4, t=1.0, tp=-0.25, tpp=0.1, U=6.0, pbc_x=pbc_x, theta_y=theta, eps_col=eps)


def maxdiff(a, b):
    """Largest |a - b| of two real or complex arrays (complex ones are compared in full: the pair matrix carries the
    y-bond phase, and an entry with phase +-i has a zero real part on both sides)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float('inf')
    return float(np.max(np.abs(a - b))) if a.size else 0.0


class CheckedDevice(obs._Device):
    """obs._Device whose axpy is checked against the host: the result in the CPU layout (GEnv.to_cpu) against
    to_cpu(dst) + alpha to_cpu(src) taken before, and the device stacks of dst and src compared."""

    def __init__(self, eng):
        super().__init__(eng)
        self.calls, self.err, self.st_diff = 0, 0.0, 0

    def axpy(self, dst, src, alpha=1.0):
        a, b = dst.to_cpu(), src.to_cpu()
        if dst is not src:
            keys = set(dst.st) | set(src.st)
            if any(k not in dst.st or k not in src.st or not np.array_equal(np.asarray(dst.st[k]), np.asarray(src.st[k]))
                   for k in keys):
                self.st_diff += 1
        super().axpy(dst, src, alpha)
        want = a + alpha*b
        scale = max(1.0, float(np.max(np.abs(want))) if want.size else 1.0)
        self.err = max(self.err, float(np.max(np.abs(dst.to_cpu() - want))) / scale if want.size else 0.0)
        self.calls += 1


def all_bonds(m):
    return [(x, 'x') for x in range(m.Lx if m.pbc_x else m.Lx - 1)] + [(x, 'y') for x in range(m.Lx)]


def hybrid_obs(g, device, checked=None):
    t0 = time.time()
    L, R, nrm, be = obs.norm_envs(g, device=device)
    envs = (L, R, nrm, checked) if checked is not None else (L, R, nrm, be)
    gr = obs.hybrid_green(g, envs=envs)
    kp, iy = obs.hybrid_kinetic_current(g, g=gr)
    cd, cs = obs.hybrid_column_corr(g, envs=envs)
    out = dict(n=obs.density(g, envs), nx=obs.rung_density(g, envs), green=gr, kinetic=np.array([kp, iy]),
               col_density=cd, col_spin=cs, pair=obs.hybrid_pair_matrix(g, all_bonds(g.model), envs=envs))
    out['seconds'] = time.time() - t0
    return out


# ------------------------------------------------------------------ g8
def gate_g8():
    G = gpu_engine()
    for pbc_x in (False, True):
        order = 'col' if pbc_x else 'snake'
        for th_name, theta in (('0', 0.0), ('0.37pi', 0.37*math.pi), ('pi', math.pi)):
            tag = f'3x4 {"pbc_x" if pbc_x else "open"} {order} theta_y {th_name}'
            t0 = time.time()
            m = model_g8(pbc_x, theta)
            c = QCDMRG(m, NU, ND, KY, order=order, seed=5)
            c.init_determinants(m.neel(NU, ND, KY), mix=1e-2, M=4)
            g = G(m, NU, ND, KY, order=order, seed=5, fold=True)
            b = G(m, NU, ND, KY, order=order, seed=5, fold=False)
            copy_state(c, g); copy_state(c, b)
            tot = comp = 0; ok_tab = True
            for cut in range(1, m.K):
                cm, adj, eta = g._fold_table(cut)
                ok_tab = ok_tab and np.array_equal(adj, g.mpo.adj[cut]) and np.array_equal(eta, g.mpo.eta[cut])
                tot += len(cm); comp += int(cm.sum())
            check(f'g8 {tag}: fold tables are mpo.adj / mpo.eta', 0.0 if ok_tab else 1.0, 0.5)
            check(f'g8 {tag}: folding active (grown / total < 1)', comp/tot, 1.0 - 1e-9)
            for st in SCHED8:
                for e in (c, g, b):
                    e.run([st], etol=0.0, tol=1e-12)
            lc, lg, lb = (e.log[-len(SCHED8):] for e in (c, g, b))
            check(f'g8 {tag}: every sweep |E_GPU - E_CPU|', max(abs(x['E'] - y['E']) for x, y in zip(lc, lg)), 1e-10,
                  E=[y['E'] for y in lg])
            check(f'g8 {tag}: every sweep discarded weight and disc_sum',
                  max(max(abs(x['disc'] - y['disc']), abs(x['disc_sum'] - y['disc_sum'])) for x, y in zip(lc, lg)), 1e-12)
            same = all(np.array_equal(x.dims, y.dims) and np.array_equal(x.codes, y.codes) for x, y in zip(c.bonds, g.bonds))
            check(f'g8 {tag}: same bonds (labels and dimensions)', 0.0 if same else 1.0, 0.5)
            check(f'g8 {tag}: every sweep |E(fold) - E(no fold)|', max(abs(x['E'] - y['E']) for x, y in zip(lg, lb)), 1e-10)
            note(f'g8 {tag}: fold vs no fold bit for bit', identical=all(x['E'] == y['E'] for x, y in zip(lg, lb)))
            vc, vg = c.variance(), g.variance()
            check(f'g8 {tag}: Delta_1, Delta_2 GPU vs CPU', max(abs(vc[0] - vg[0]), abs(vc[1] - vg[1])), 1e-10, var_cpu=list(vc))
            check(f'g8 {tag}: <H> (device expect vs CPU)', abs(c.energy() - g.energy()), 1e-10)
            check(f'g8 {tag}: <S^2> (device expect vs CPU)', abs(c.s2() - g.s2()), 1e-10)
            h = g._build_mpo(h=1.0)
            s2 = g._build_mpo(h=0.0, s2=1.0, s2_const=g.sz*(g.sz + 1))
            for name, mpo in (('<H>', h), ('<S^2>', s2)):
                check(f'g8 {tag}: expect {name} device vs host',
                      abs(g.expect(mpo, device=True)[0] - g.expect(mpo, device=False)[0]), 1e-10)
            host = hybrid_obs(g, False)
            chk = CheckedDevice(g)
            dev = hybrid_obs(g, True, checked=chk)
            for k in ('n', 'nx', 'green', 'kinetic', 'col_density', 'col_spin', 'pair'):
                check(f'g8 {tag}: obs {k} device vs host', maxdiff(dev[k], host[k]), 1e-9)
            check(f'g8 {tag}: _Device.axpy vs host ({chk.calls} calls)', chk.err if chk.calls else 1.0, 1e-12)
            check(f'g8 {tag}: device stacks of axpy operands equal', float(chk.st_diff), 0.5)
            note(f'g8 {tag}', seconds=round(time.time() - t0, 1), E_last=lg[-1]['E'], D=lg[-1]['D'],
                 obs_host_s=round(host['seconds'], 2), obs_dev_s=round(dev['seconds'], 2))


# ------------------------------------------------------------------ driver
DRV_ARGS = ['--basis', 'hybrid', '--model', 'custom', '--t', '1', '--tp', '-0.25', '--U', '4', '--Lx', '4', '--Ly', '3',
            '--nup', '5', '--ndn', '5', '--ladder', 'smoke', '--pin-lambda', '4', '--pin-until', '64', '--penalty', '0.1',
            '--penalty-release', 'last', '--measure-full', '--theta-y', '0.37pi', '--no-checkpoint']


def run_driver(engine, out):
    r = subprocess.run([sys.executable, DRIVER] + DRV_ARGS + ['--engine', engine, '--out', out],
                       capture_output=True, text=True, cwd=ROOT)
    with open(os.path.join(out + '.log'), 'w') as f:
        f.write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    res = json.load(open(os.path.join(out, 'result.json'))) if os.path.exists(os.path.join(out, 'result.json')) else None
    lines = [json.loads(l) for l in open(os.path.join(out, 'sweeps.jsonl'))] if os.path.exists(
        os.path.join(out, 'sweeps.jsonl')) else []
    if r.returncode != 0:
        print(r.stderr[-3000:], flush=True)
    return r.returncode, res, lines


def gate_driver():
    with tempfile.TemporaryDirectory() as tmp:
        runs = {}
        for engine in ('gpu', 'cpu'):
            t0 = time.time()
            rc, res, lines = run_driver(engine, os.path.join(tmp, engine))
            check(f'driver {engine}: exit code 0 and no stop', 0.0 if rc == 0 and res and res['end']['stop'] is None else 1.0, 0.5)
            runs[engine] = (res, lines)
            note(f'driver {engine}', seconds=round(time.time() - t0, 1), rows=len(lines))
        (rg, lg), (rc_, lc) = runs['gpu'], runs['cpu']
        if rg is None or rc_ is None:
            check('driver: both runs wrote result.json', 1.0, 0.5)
            return
        relg = [l for l in lg if 'pin_release' in l]
        relc = [l for l in lc if 'pin_release' in l]
        check('driver gpu: one pin release, MPO equal to a fresh unpinned one',
              0.0 if len(relg) == 1 and relg[0]['mpo_equal_fresh_unpinned'] is True else 1.0, 0.5)
        if relg and relc:
            check('driver gpu: |H_after - (H_before - field)|', abs(relg[0]['H_after_minus_expected']), 1e-9)
            check('driver: pin release H_before, H_after GPU vs CPU',
                  max(abs(relg[0]['H_before'] - relc[0]['H_before']), abs(relg[0]['H_after'] - relc[0]['H_after'])), 1e-8)
        sg, sc = rg['stages'], rc_['stages']
        check('driver: same number of stages', 0.0 if len(sg) == len(sc) else 1.0, 0.5)
        d = 0.0
        for a, b in zip(sg, sc):
            for k in ('E_dav', 'H', 'S2'):
                if k in a and k in b and a[k] is not None and b[k] is not None:
                    d = max(d, abs(a[k] - b[k]))
        check('driver: every stage E_dav, H, <S^2> GPU vs CPU', d, 1e-8)
        check('driver: last stage released pin and penalty (GPU)',
              0.0 if sg[-1].get('released') == ['pin released', 'penalty released'] else 1.0, 0.5)
        check("driver: k', I_y GPU vs CPU", max(abs(sg[-1]['kprime'] - sc[-1]['kprime']), abs(sg[-1]['I_y'] - sc[-1]['I_y'])), 1e-8)
        zg = np.load(os.path.join(tmp, 'gpu', sg[-1]['full_file']))
        zc = np.load(os.path.join(tmp, 'cpu', sc[-1]['full_file']))
        dz = max(maxdiff(zg[k], zc[k]) for k in ('green', 'column_density', 'column_spin', 'pair'))
        check('driver: full_M256.npz green, column correlations, pair GPU vs CPU', dz, 1e-7)
        note('driver: sweeps', gpu=sum(1 for l in lg if 'E' in l and 'i' in l), cpu=sum(1 for l in lc if 'E' in l and 'i' in l))


GATES = {'g8': gate_g8, 'driver': gate_driver}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', default='all', choices=list(GATES) + ['all'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    t0 = time.time()
    for name, fn in GATES.items():
        if a.gate in (name, 'all'):
            print(f'gate {name}', flush=True)
            t1 = time.time()
            try:
                fn()
            except Exception as e:                                      # a crash is a failure, the other gates still run
                import traceback
                traceback.print_exc()
                FAIL.append((f'gate {name} raised {type(e).__name__}: {e}', float('nan')))
            print(f'gate {name}: {time.time() - t1:.1f} s', flush=True)
    print(f'{len(FAIL)} failures, {time.time() - t0:.1f} s', flush=True)
    for f in FAIL:
        print('  FAIL', f)
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(gate=a.gate, failures=len(FAIL), results=RESULTS), fh, indent=1, default=str)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
