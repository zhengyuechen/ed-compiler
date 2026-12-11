#!/usr/bin/env python3
"""edc.qcdmrg lattice models (edc.qcdmrg.lattice) on the GPU engine (QCDMRGGPU) against the CPU engine, the device
measurements (QCDMRGGPU.expect, edc.qcdmrg.obs on the device), the free-fermion image convention of the 4x4 torus and
the production driver bench/dmrg/qcdmrg/run_cylinder.py.  Runs on a GPU node (gate c0 alone also without one).

Gate c0, free fermions on the 4x4 torus (U = 0, only t, t', t''; the L7e hops t = 1, t' = 0.07, t'' = -0.05 and the L7h
hops t = 2.08, t' = -0.17, t'' = 0.19): on L = 4 the two images of a third-neighbour pair (2, 0), (-2, 0) fall on one
pair and add up (edc.hubbard convention), so the band is eps(k) = -2 t (cos k_x + cos k_y) - 4 t' cos k_x cos k_y -
2 t'' (cos 2 k_x + cos 2 k_y).  The sum of the lowest levels of eps(k) against the hopping matrix of the model (< 1e-12)
and against DMRG (CPU engine, col and snake, (n_up, n_down) = (2, 1), (3, 2): < 1e-10); the sum with one image only (t''
not doubled) is reported to show that the check tells the two conventions apart.
Gate g2, GPU against CPU sweep by sweep: 3x4 open and pbc_x, col and snake, all ten terms on (t'' included, V_ud != t_c)
plus random on-site energies, sector (6, 5), from the same MPS: two sweeps with alpha = 1e-3 and two with alpha = 0 at M
= 48; every sweep energy within 1e-10, the largest discarded weight and disc_sum within 1e-12, the same bond dimensions;
at the end <H>, <S^2> (device expect on the GPU side) and the variances Delta_1, Delta_2 within 1e-10.
Gate g3, Hermitian folding on the lattice MPO: the fold tables of QCDMRGGPU come from mpo.adj / mpo.eta (the number of
channels grown is reported and has to be below the total at some cut), and fold=True against fold=False from the same
MPS, the schedule of g2: every sweep energy within 1e-12 (or bit for bit).
Gate g5, device measurements against the host ones on the same MPS (3x4 pbc_x snake and open col after the g2
schedule): obs.density, rung_density, green (all i, j), spin_corr, dens_corr, pair_corr (two reference bonds against all
nearest-neighbour bonds) with norm_envs(device=True) against norm_envs(device=False), and QCDMRGGPU.expect of H and S^2
on the device against the host contraction: < 1e-10.
Gate abort, a sweep that raises (QCDMRGGPU.sweep drops each environment once used, so an aborted sweep leaves the
right environments half released): 3x4 open snake, the g2 schedule, against a run without the exception.  (a) _split
raises at the first step (after the solve released R[2], before any split changed the MPS): R = None, center 0, the
next sweeps rebuild R and give every sweep energy, discarded weight, disc_sum, bond and step bit for bit as the run
without it.  (b) _split raises in the middle of the right-to-left half, (c) in the middle of the left-to-right half
(the MPS is mixed canonical): R = None, center None; the next sweep canonicalizes first (one note); its first Davidson
energy is at most <H> of the interrupted state + 1e-9 (variational: that state is in the space of the first step);
the schedule runs, R[2..K] are there, and the final energy is within max(1e-6, 10 |last change of the reference|) of
the run without the exception.
Gate driver, bench/dmrg/qcdmrg/run_cylinder.py on 2x4 open (smoke ladder, M = 64, 256 (exact rank), no pulse): L7e at N
= 10 (5, 5) and its particle-hole image L7h at N = 6 (3, 3) with the edge potential: |E_e_equiv(h) - <H>(e)| < 1e-9; the
records have the fields extrapolate.py reads, and extrapolate.py --window 2 on the run gives a valid window; result.json
has the git SHA field and the driver's sha256.

    python tests/test_qcdmrg_lattice_gpu.py [--gate c0|g2|g3|g5|abort|driver|all] [--json FILE]

All gates together take a few minutes on one H100 (the 3x4 sweeps of the CPU engine dominate).
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edc.qcdmrg.lattice import RealSpaceHubbardModel
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg import obs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAIL, RESULTS = [], []
ALL10 = dict(t=1.0, tp=-0.27, tpp=0.11, tn=0.31, tnp=0.07, tnpp=-0.05, U=5.3, V=0.29, Vud=0.17, tc=0.23,
             allow_su2_breaking=True)
SCHED = [(48, 1, 1e-3), (48, 1, 1e-3), (48, 1, 0.0), (48, 1, 0.0)]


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


def lattice_case(pbc_x, order, seed=7):
    eps = np.random.default_rng(seed).uniform(-0.1, 0.1, 12)
    return RealSpaceHubbardModel(3, 4, pbc_x=pbc_x, eps=eps, **ALL10)


# ------------------------------------------------------------------ c0
def band(Lx, Ly, t, tp, tpp, images=2):
    k = [(2*math.pi*i/Lx, 2*math.pi*j/Ly) for i in range(Lx) for j in range(Ly)]
    f = images/2.0                                                   # 1: both images, 1/2: one
    return np.sort([-2*t*(math.cos(a) + math.cos(b)) - 4*tp*math.cos(a)*math.cos(b) - 2*f*tpp*(math.cos(2*a) + math.cos(2*b))
                    for a, b in k])


def gate_c0():
    for tag, (t, tp, tpp) in (('L7e hops', (1.0, 0.07, -0.05)), ('L7h hops', (2.08, -0.17, 0.19))):
        m = RealSpaceHubbardModel(4, 4, t=t, tp=tp, tpp=tpp, pbc_x=True)
        h = np.zeros((16, 16))
        for (a, b), v in m.hop.items():
            h[a, b] -= v; h[b, a] -= v
        e_mat = np.sort(np.linalg.eigvalsh(h))
        e_k = band(4, 4, t, tp, tpp)
        check(f'c0 {tag}: levels of the model hopping matrix vs eps(k) (two images)', float(np.max(np.abs(e_mat - e_k))), 1e-12)
        for nu, nd in ((2, 1), (3, 2)):
            Eex = float(e_k[:nu].sum() + e_k[:nd].sum())
            e1 = band(4, 4, t, tp, tpp, images=1)
            note(f'c0 {tag} ({nu},{nd}): sum eps with one image of t\'\' differs by', d=float(e1[:nu].sum() + e1[:nd].sum() - Eex))
            for order in ('col', 'snake'):
                eng = QCDMRG(m, nu, nd, 0, order=order, seed=3, svd_floor=1e-13)
                eng.init_determinants(m.neel(nu, nd), mix=1e-2, M=4)
                E = eng.run([(4096, 2, 1e-5), (4096, 12, 0.0)], etol=1e-13, tol=1e-12)
                check(f'c0 4x4 torus {tag} ({nu},{nd}) {order}: |E_DMRG - sum eps(k)|', abs(E - Eex), 1e-10, E=E, E_exact=Eex)


# ------------------------------------------------------------------ g2, g3
def run_pair(a, b, sched=SCHED):
    """The schedule on two engines from the same state, one sweep at a time: the logs of both."""
    for st in sched:
        a.run([st], etol=0.0, tol=1e-12)
        b.run([st], etol=0.0, tol=1e-12)
    return a.log[-len(sched):], b.log[-len(sched):]


def gate_g2():
    G = gpu_engine()
    for pbc_x in (False, True):
        for order in ('col', 'snake'):
            tag = f'3x4 {"pbc_x" if pbc_x else "open"} {order}'
            m = lattice_case(pbc_x, order)
            c = QCDMRG(m, 6, 5, 0, order=order, seed=5)
            c.init_determinants(m.neel(6, 5), mix=1e-2, M=4)
            g = G(m, 6, 5, 0, order=order, seed=5)
            copy_state(c, g)
            t0 = time.time()
            lc, lg = run_pair(c, g)
            dE = max(abs(x['E'] - y['E']) for x, y in zip(lc, lg))
            dd = max(max(abs(x['disc'] - y['disc']), abs(x['disc_sum'] - y['disc_sum'])) for x, y in zip(lc, lg))
            same = all(np.array_equal(x.dims, y.dims) and np.array_equal(x.codes, y.codes) for x, y in zip(c.bonds, g.bonds))
            check(f'g2 {tag}: every sweep |E_GPU - E_CPU|', dE, 1e-10, E=[x['E'] for x in lg])
            check(f'g2 {tag}: every sweep discarded weight and disc_sum', dd, 1e-12)
            check(f'g2 {tag}: same bonds (labels and dimensions)', 0.0 if same else 1.0, 0.5)
            vc, vg = c.variance(), g.variance()
            check(f'g2 {tag}: Delta_1, Delta_2', max(abs(vc[0] - vg[0]), abs(vc[1] - vg[1])), 1e-10, var_cpu=list(vc))
            check(f'g2 {tag}: <H> (device expect vs CPU)', abs(c.energy() - g.energy()), 1e-10)
            check(f'g2 {tag}: <S^2> (device expect vs CPU)', abs(c.s2() - g.s2()), 1e-10)
            note(f'g2 {tag}', seconds=round(time.time() - t0, 1), E_last=lg[-1]['E'], D=lg[-1]['D'])


def gate_g3():
    G = gpu_engine()
    for pbc_x, order in ((False, 'snake'), (True, 'col')):
        tag = f'3x4 {"pbc_x" if pbc_x else "open"} {order}'
        m = lattice_case(pbc_x, order)
        c = QCDMRG(m, 6, 5, 0, order=order, seed=5)
        c.init_determinants(m.neel(6, 5), mix=1e-2, M=4)
        a, b = G(m, 6, 5, 0, order=order, seed=5, fold=True), G(m, 6, 5, 0, order=order, seed=5, fold=False)
        copy_state(c, a); copy_state(c, b)
        tot = comp = 0
        for cut in range(1, m.K):
            cm, adj, eta = a._fold_table(cut)
            ok_tab = np.array_equal(adj, a.mpo.adj[cut]) and np.array_equal(eta, a.mpo.eta[cut])
            if not ok_tab:
                break
            tot += len(cm); comp += int(cm.sum())
        check(f'g3 {tag}: fold tables are mpo.adj / mpo.eta', 0.0 if ok_tab else 1.0, 0.5)
        note(f'g3 {tag}: channels grown with folding / all (cuts 1..K-1)', grown=comp, total=tot, share=round(comp/tot, 3))
        check(f'g3 {tag}: folding active (grown / total < 1)', comp/tot, 1.0 - 1e-9)
        la, lb = run_pair(a, b)
        d = max(abs(x['E'] - y['E']) for x, y in zip(la, lb))
        note(f'g3 {tag}: fold=True vs fold=False bit for bit', identical=all(x['E'] == y['E'] for x, y in zip(la, lb)))
        check(f'g3 {tag}: every sweep |E(fold) - E(no fold)|', d, 1e-12)


# ------------------------------------------------------------------ abort
class _Abort(Exception):
    pass


def gate_abort():
    G = gpu_engine()
    m = lattice_case(False, 'snake')

    def fresh():
        c = QCDMRG(m, 6, 5, 0, order='snake', seed=5)
        c.init_determinants(m.neel(6, 5), mix=1e-2, M=4)
        g = G(m, 6, 5, 0, order='snake', seed=5)
        copy_state(c, g)
        return g

    def rows(log):
        return [(r['E'], r['disc'], r['disc_sum'], r['D'], r['n_act']) for r in log]

    ref = fresh()
    ref.run(SCHED, etol=0.0, tol=1e-12)
    K = ref.K
    dref = abs(ref.log[-1]['E'] - ref.log[-2]['E'])
    tolE = max(1e-6, 10*dref)
    for tag, at in (('(a) first split', 0), ('(b) right-to-left half', (K-1) + (K-1)//2),
                    ('(c) left-to-right half', (K-1)//2)):
        st0 = SCHED[0]
        g = fresh()
        orig, calls = g._split, [0]

        def bad(*a, **k):
            calls[0] += 1
            if calls[0] - 1 == at:
                raise _Abort()
            return orig(*a, **k)
        g._split = bad
        raised = False
        try:
            g.sweep(st0[0], tol=1e-12, alpha=st0[2])
        except _Abort:
            raised = True
        del g._split
        want = 0 if at == 0 else None
        check(f'abort {tag}: the sweep raised, R = None, center {want}',
              0.0 if (raised and g.R is None and g.center == want) else 1.0, 0.5, center=g.center)
        E_int = g.energy() if at else None
        try:
            g.run(SCHED, etol=0.0, tol=1e-12)
            err = None
        except Exception as e:
            err = repr(e)
        check(f'abort {tag}: the next sweeps run', 0.0 if err is None else 1.0, 0.5, error=err)
        if err is not None:
            continue
        ok_R = all(isinstance(g.R[c], type(ref.R[c])) for c in range(2, K+1))
        check(f'abort {tag}: R[2..K] present after the run', 0.0 if ok_R else 1.0, 0.5)
        if at == 0:
            same = rows(g.log) == rows(ref.log) and [x['steps'] for x in g.log] == [x['steps'] for x in ref.log]
            check(f'abort {tag}: every sweep (energy, discarded weight, disc_sum, bond, steps) bit for bit as without '
                  'the exception', 0.0 if same else 1.0, 0.5, E=[r['E'] for r in g.log], E_ref=[r['E'] for r in ref.log])
            check(f'abort {tag}: no canonicalize note', float(len(getattr(g, 'notes', []))), 0.5)
        else:
            check(f'abort {tag}: one canonicalize note', 0.0 if len(getattr(g, 'notes', [])) == 1 else 1.0, 0.5)
            E1 = g.log[0]['steps'][0][1]
            check(f'abort {tag}: first Davidson energy after it - <H> of the interrupted state', max(E1 - E_int, 0.0), 1e-9,
                  E_first=E1, H_interrupted=E_int)
            dE = abs(g.log[-1]['E'] - ref.log[-1]['E'])
            check(f'abort {tag}: final |E - E(without the exception)|', dE, tolE, E=g.log[-1]['E'], E_ref=ref.log[-1]['E'],
                  ref_last_change=dref)


# ------------------------------------------------------------------ g5
def nn_bonds(m):
    out = set()
    for x in range(m.Lx):
        for y in range(m.Ly):
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = x + dx, (y + dy) % m.Ly
                if nx >= m.Lx:
                    if not m.pbc_x:
                        continue
                    nx %= m.Lx
                a, b = m.site(x, y), m.site(nx, ny)
                if a != b:
                    out.add((min(a, b), max(a, b)))
    return sorted(out)


def gate_g5():
    G = gpu_engine()
    for pbc_x, order in ((True, 'snake'), (False, 'col')):
        tag = f'3x4 {"pbc_x" if pbc_x else "open"} {order}'
        m = lattice_case(pbc_x, order)
        g = G(m, 6, 5, 0, order=order, seed=5)
        g.init_determinants(m.neel(6, 5), mix=1e-2, M=4)
        g.run(SCHED, etol=0.0, tol=1e-12)
        bl = nn_bonds(m)
        ref = [bl[0], bl[-1]]
        res = {}
        for dev in (False, True):
            t0 = time.time()
            envs = obs.norm_envs(g, device=dev)
            res[dev] = dict(n=obs.density(g, envs), nx=obs.rung_density(g, envs), G=obs.green(g, envs=envs),
                            S=obs.spin_corr(g, envs=envs), D=obs.dens_corr(g, envs=envs), P=obs.pair_corr(g, ref, bl, envs=envs),
                            seconds=time.time() - t0)
        for k in ('n', 'nx', 'G', 'S', 'D', 'P'):
            check(f'g5 {tag}: obs {k} device vs host', float(np.max(np.abs(res[True][k] - res[False][k]))), 1e-10)
        note(f'g5 {tag}: obs seconds', host=round(res[False]['seconds'], 2), device=round(res[True]['seconds'], 2))
        h = g._build_mpo(h=1.0)
        s2 = g._build_mpo(h=0.0, s2=1.0, s2_const=g.sz*(g.sz + 1))
        for name, mpo in (('<H>', h), ('<S^2>', s2)):
            check(f'g5 {tag}: expect {name} device vs host', abs(g.expect(mpo, device=True)[0] - g.expect(mpo, device=False)[0]), 1e-10)


# ------------------------------------------------------------------ driver
def bench_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'bench', 'dmrg', 'qcdmrg', name + '.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def gate_driver():
    drv = os.path.join(ROOT, 'bench', 'dmrg', 'qcdmrg', 'run_cylinder.py')
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for model, nu, nd in (('L7e', 5, 5), ('L7h', 3, 3)):
            d = os.path.join(tmp, model)
            cmd = [sys.executable, drv, '--model', model, '--Lx', '2', '--Ly', '4', '--nup', str(nu), '--ndn', str(nd),
                   '--ladder', 'smoke', '--mmax', '256', '--no-pulse', '--engine', 'gpu', '--out', d]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(
                [os.path.join(ROOT, 'src')] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))))
            check(f'driver {model} exit code', float(p.returncode), 0.5)
            if p.returncode:
                print(p.stdout[-3000:], p.stderr[-3000:], flush=True)
                return
            res = json.load(open(os.path.join(d, 'result.json')))
            out[model] = res
            st = res['stages'][-1]
            need = ('stage_end', 'H', 'E_dav', 'S2', 'var1', 'var2', 'disc_sum', 'nx', 'penalty')
            check(f'driver {model}: stage fields {need}', float(sum(k not in st for k in need)), 0.5)
            check(f'driver {model}: every stage has tail and tail_kind (geometric or oscillation)',
                  float(sum(('tail' not in s_) + (s_.get('tail_kind') not in ('geometric', 'oscillation')) for s_ in res['stages'])),
                  0.5, tails=[(s_['stage_end'], s_.get('tail'), s_.get('tail_kind'), s_.get('converged')) for s_ in res['stages']])
            sw = [json.loads(l) for l in open(os.path.join(d, 'sweeps.jsonl'))]
            sw = [r for r in sw if 'i' in r and 'M' in r]
            mk = ('pool_used_gib', 'pool_total_gib', 'pool_used_hw_gib', 'pool_total_hw_gib', 'dev_used_hw_gib',
                  'peak_vram_gib')
            check(f'driver {model}: every sweep has {mk}, used <= used high water <= total high water <= device high '
                  'water, used <= total <= peak',
                  float(sum(any(k not in r for k in mk) or not (r['pool_used_gib'] <= r['pool_used_hw_gib'] + 1e-12
                                                               and r['pool_used_hw_gib'] <= r['pool_total_hw_gib'] + 1e-12
                                                               and r['pool_total_hw_gib'] <= r['dev_used_hw_gib'] + 1e-12
                                                               and r['pool_used_gib'] <= r['pool_total_gib'] + 1e-12
                                                               and r['pool_total_gib'] <= r['peak_vram_gib'] + 1e-12)
                            for r in sw)) + (0.0 if sw else 1.0), 0.5,
                  pool=[(r['M'], r.get('pool_used_gib'), r.get('pool_used_hw_gib'), r.get('pool_total_gib'),
                         r.get('pool_total_hw_gib'), r.get('dev_used_hw_gib'), r.get('hw_sample_seconds'), r.get('seconds'))
                        for r in sw])
            check(f'driver {model}: header maxsub 24', 0.0 if res['header'].get('maxsub') == 24 else 1.0, 0.5)
            hd = res['header']
            check(f'driver {model}: header has git SHA field and driver sha256',
                  0.0 if ('sha' in hd['edc_git'] and len(hd['driver_sha256']) == 64) else 1.0, 0.5)
            ex = bench_module('extrapolate')
            r = ex.extrapolate(ex.stages(os.path.join(d, 'sweeps.jsonl')), last=2)
            check(f'driver {model}: extrapolate.py --window 2 valid', 0.0 if r['valid'] else 1.0, 0.5, reasons=r.get('reasons'))
            note(f'driver {model}', H=st['H'], S2=st['S2'], var2=st['var2'], seconds=round(time.time() - t0, 1),
                 E_e_equiv=st.get('E_e_equiv'))
        # a sweep that raises: the driver writes an error row (pool_now() and the device fields) and exits nonzero
        d = os.path.join(tmp, 'fail')
        wrap = ('import runpy, sys\n'
                'import edc.qcdmrg.gpu as g\n'
                'orig, n = g.QCDMRGGPU.sweep, [0]\n'
                'def sweep(self, *a, **k):\n'
                '    n[0] += 1\n'
                '    if n[0] == 2:\n'
                '        raise RuntimeError("injected")\n'
                '    return orig(self, *a, **k)\n'
                'g.QCDMRGGPU.sweep = sweep\n'
                'sys.argv = sys.argv[1:]\n'
                'runpy.run_path(sys.argv[0], run_name="__main__")\n')
        cmd = [sys.executable, '-c', wrap, drv, '--model', 'L7e', '--Lx', '2', '--Ly', '4', '--nup', '5', '--ndn', '5',
               '--ladder', 'smoke', '--mmax', '256', '--no-pulse', '--engine', 'gpu', '--out', d]
        p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(
            [os.path.join(ROOT, 'src')] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))))
        sw = [json.loads(l) for l in open(os.path.join(d, 'sweeps.jsonl'))] if os.path.exists(os.path.join(d, 'sweeps.jsonl')) else []
        er = [r for r in sw if 'error' in r]
        ek = ('i', 'M', 'alpha', 'error', 'seconds', 'where', 'dev_used_hw_gib', 'dev_last_gib', 'dev_total_gib', 'maxsub',
              'pool_used_gib', 'pool_total_gib', 'pool_total_hw_gib')
        check('driver: a sweep that raises exits nonzero', 0.0 if p.returncode else 1.0, 0.5)
        check(f'driver: a sweep that raises writes one error row with {ek}',
              0.0 if (len(er) == 1 and all(k in er[0] for k in ek) and 'RuntimeError: injected' in er[0]['error']) else 1.0,
              0.5, rows=er, stderr=p.stderr[-2000:] if not er else None)
        e, h = out['L7e']['stages'][-1], out['L7h']['stages'][-1]
        check('driver: particle-hole |E_e_equiv(L7h, N=6) - <H>(L7e, N=10)| (2x4 open, edge eps)', abs(h['E_e_equiv'] - e['H']),
              1e-9, ph=out['L7h']['header']['ph'])


GATES = dict(c0=gate_c0, g2=gate_g2, g3=gate_g3, g5=gate_g5, abort=gate_abort, driver=gate_driver)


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
            fn()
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
