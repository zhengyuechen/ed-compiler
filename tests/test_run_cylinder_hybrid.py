"""CPU checks of the hybrid options of bench/dmrg/qcdmrg/run_cylinder.py (H2): --theta-y parsing, the refused option
combinations, the ladders (b2, ramp, smoke unchanged; b2x, ramp16k extend them), the column-pin release on the same
engine (the MPO equals a fresh unpinned MPO element by element; the next sweep from the same MPS gives the same energy
on the released and on a fresh engine), the driver end to end (hybrid against lattice at exact rank, pin and penalty
release, --measure-full).  Run on the CPU test host: PYTHONPATH=src python tests/test_run_cylinder_hybrid.py (or pytest)"""
import contextlib
import importlib.util
import json
import math
import os
import tempfile

import numpy as np

from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg.hybrid import HybridHubbardCylinder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def driver():
    spec = importlib.util.spec_from_file_location('run_cylinder', os.path.join(ROOT, 'bench', 'dmrg', 'qcdmrg',
                                                                                'run_cylinder.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = driver()


@contextlib.contextmanager
def raises_exit():
    """The block must end in SystemExit with a nonzero or message code (no pytest needed)."""
    try:
        yield
    except SystemExit as e:
        assert e.code not in (0, None), e.code
        return
    raise AssertionError('no SystemExit')


def test_parse_theta_y():
    cases = {'0': 0.0, 'pi': math.pi, '0.37pi': 0.37*math.pi, '3pi/4': 0.75*math.pi, 'pi/4': 0.25*math.pi,
             '2*pi': 2*math.pi, '-pi/2': -0.5*math.pi, '1.25': 1.25, ' pi ': math.pi}
    for s, v in cases.items():
        assert abs(RC.parse_theta_y(s) - v) <= 1e-15, (s, RC.parse_theta_y(s), v)
    for s in ('pie', 'x', 'pi/0', 'nan', 'inf', '2pix'):
        with raises_exit():
            RC.parse_theta_y(s)


def test_ladders():
    b2 = [(250, [1e-3, 1e-3, 3e-4, 1e-4], 1e-5, 24, 1e-5), (500, [3e-4, 1e-4, 3e-5], 1e-5, 30, 1e-6),
          (1000, [1e-4, 3e-5, 1e-5], 1e-6, 36, 1e-6), (2000, [1e-4, 3e-5, 1e-5, 3e-6], 1e-6, 40, 1e-7),
          (4000, [3e-5, 1e-5, 3e-6], 1e-7, 40, 1e-7), (8000, [1e-5, 3e-6], 1e-7, 40, 1e-7)]
    ramp = [(250, [1e-3], 1e-5, 24, 1e-5), (500, [1e-4], 1e-5, 30, 1e-6), (1000, [1e-4], 1e-6, 36, 1e-6),
            (2000, [3e-5], 1e-6, 40, 1e-7), (4000, [1e-5], 1e-7, 40, 1e-7), (6000, [1e-5], 1e-7, 40, 1e-7),
            (8000, [3e-6], 1e-7, 40, 1e-7)]
    smoke = [(64, [1e-3, 1e-5], 1e-10, 400, 1e-10), (256, [1e-5], 1e-10, 400, 1e-10)]
    assert RC.LADDERS['b2'] == b2 and RC.LADDERS['ramp'] == ramp and RC.LADDERS['smoke'] == smoke
    assert RC.LADDERS['b2x'][:len(b2)] == b2 and RC.LADDERS['ramp16k'][:len(ramp)] == ramp
    assert [s[0] for s in RC.LADDERS['b2x'][len(b2):]] == [12000, 16000]
    assert [s[0] for s in RC.LADDERS['ramp16k'][len(ramp):]] == [12000, 16000]
    for s in RC.LADDERS['b2x'] + RC.LADDERS['ramp16k']:
        assert len(s) == 5 and all(0 < a <= 1e-3 for a in s[1])


def test_refused_combinations():
    base = ['--Lx', '2', '--Ly', '4', '--nup', '3', '--ndn', '3', '--engine', 'cpu', '--ladder', 'smoke']
    bad = [['--model', 'custom', '--theta-y', '0.37pi'],                     # lattice: 0 or pi only
           ['--model', 'custom', '--ky', '1'],
           ['--model', 'custom', '--ky-order', 'asc'],
           ['--model', 'custom', '--measure-full'],
           ['--model', 'L7e', '--basis', 'hybrid'],                          # hybrid: custom with t, tp, tpp, U
           ['--model', 'custom', '--basis', 'hybrid', '--tn', '0.5'],
           ['--model', 'custom', '--basis', 'hybrid', '--Vud', '0.1', '--tc', '0.1'],
           ['--model', 'custom', '--basis', 'hybrid', '--pin-lambda', '4', '--pin-until', '32']]   # field never acts
    with tempfile.TemporaryDirectory() as tmp:
        for i, extra in enumerate(bad):
            with raises_exit():
                RC.main(base + extra + ['--out', os.path.join(tmp, str(i))])
        assert not os.path.exists(os.path.join(tmp, '0', 'sweeps.jsonl'))


def copy_mps(src, dst):
    dst.bonds = [dst.space.bond(np.array(b.codes), np.array(b.dims)) for b in src.bonds]
    dst.lays = [dst._layout(p) for p in range(dst.K)]
    dst.T = [np.array(t) for t in src.T]
    dst.center = src.center
    dst.invalidate()


def test_pin_release_same_engine():
    Lx, Ly, nu, nd = 4, 3, 5, 5
    par = dict(t=1.0, tp=-0.25, U=4.0, theta_y=0.37*math.pi)
    for penalty in (0.0, 0.1):
        model = HybridHubbardCylinder(Lx, Ly, eps_col=RC.pin_eps_col(Lx, '4', 0.25), **par)
        eng = QCDMRG(model, nu, nd, 0, order='snake', penalty=penalty, seed=3)
        eng.init_determinants(model.neel(nu, nd, 0), mix=1e-3, M=4)
        eng.run([(48, 2, 1e-4), (48, 2, 0.0)], tol=1e-9, maxit=200)
        assert eng.center == 0
        H_pinned = eng.energy()                                         # caches the pinned <H> MPO in the engine
        model.eps_col[:] = 0.0
        for cached in ('_h_mpo', '_rdm_mpo'):
            eng.__dict__.pop(cached, None)
        eng.set_penalty(eng.penalty)
        fresh_model = HybridHubbardCylinder(Lx, Ly, **par)
        fresh = QCDMRG(fresh_model, nu, nd, 0, order='snake', penalty=penalty, seed=3)
        assert RC.mpo_equal(eng.mpo, fresh.mpo), penalty               # released MPO = fresh unpinned MPO, bit for bit
        assert RC.mpo_equal(eng.mpo, fresh_model.build_mpo(eng.order, h=1.0, s2=penalty,
                                                           s2_const=penalty*eng.sz*(eng.sz + 1)))
        copy_mps(eng, fresh)
        e_rel, e_new = eng.energy(), fresh.energy()
        assert abs(e_rel - e_new) <= 1e-12, (penalty, e_rel, e_new)
        assert abs(e_rel - H_pinned) > 1e-3                            # the field term is gone from <H>
        eng.run([(48, 1, 0.0)], tol=1e-10, maxit=200)
        fresh.run([(48, 1, 0.0)], tol=1e-10, maxit=200)
        assert abs(eng.log[-1]['E'] - fresh.log[-1]['E']) <= 1e-12, (penalty, eng.log[-1]['E'], fresh.log[-1]['E'])
        assert abs(eng.energy() - fresh.energy()) <= 1e-12


def run(args, out):
    rc = RC.main(args + ['--engine', 'cpu', '--out', out])
    res = json.load(open(os.path.join(out, 'result.json')))
    lines = [json.loads(l) for l in open(os.path.join(out, 'sweeps.jsonl'))]
    return rc, res, lines


def test_driver_hybrid_against_lattice():
    """2x4 open (K = 8, M = 256 is exact rank): the lattice ground state energy equals the lowest of the four hybrid
    k_y sectors, at theta_y = 0 and pi."""
    common = ['--model', 'custom', '--t', '1', '--tp', '-0.25', '--U', '4', '--Lx', '2', '--Ly', '4', '--nup', '3',
              '--ndn', '3', '--ladder', 'smoke', '--mmax', '256', '--no-pulse']
    with tempfile.TemporaryDirectory() as tmp:
        for th in ('0', 'pi'):
            rc, res, _ = run(common + ['--theta-y', th], os.path.join(tmp, f'lat{th}'))
            assert rc == 0
            e_lat = res['stages'][-1]['H']
            e_hyb = []
            for ky in range(4):
                rc, res, _ = run(common + ['--basis', 'hybrid', '--theta-y', th, '--ky', str(ky)],
                                 os.path.join(tmp, f'hyb{th}_{ky}'))
                assert rc == 0 and res['header']['basis'] == 'hybrid' and res['header']['sector'] == [3, 3, ky]
                e_hyb.append(res['stages'][-1]['H'])
            assert abs(min(e_hyb) - e_lat) <= 1e-9, (th, e_lat, e_hyb)


def test_driver_pin_penalty_measure_full():
    args = ['--basis', 'hybrid', '--model', 'custom', '--t', '1', '--tp', '-0.25', '--U', '4', '--Lx', '4', '--Ly', '3',
            '--nup', '5', '--ndn', '5', '--ladder', 'smoke', '--pin-lambda', '4', '--pin-until', '64', '--penalty', '0.1',
            '--penalty-release', 'last', '--measure-full', '--theta-y', '0.37pi', '--ky-order', 'energy']
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'pin')
        rc, res, lines = run(args, out)
        assert rc == 0 and res['end']['stop'] is None
        head = res['header']
        assert head['pin_lambda'] == '4' and head['pin_until'] == 64 and len(head['eps_col']) == 4
        assert abs(head['theta_y_rad'] - 0.37*math.pi) <= 1e-15 and head['ky_order']['name'] == 'energy'
        rel = [l for l in lines if 'pin_release' in l]
        assert len(rel) == 1 and rel[0]['pin_release'] == 256 and rel[0]['mpo_equal_fresh_unpinned'] is True
        assert abs(rel[0]['H_after_minus_expected']) <= 1e-9 and abs(rel[0]['field_energy']) > 1e-3
        pen = [l for l in lines if 'penalty_release' in l]
        assert len(pen) == 1 and pen[0]['penalty_after'] == 0.0
        st = res['stages']
        assert st[0]['penalty'] == 0.1 and st[-1]['penalty'] == 0.0 and all('S2' in s for s in st)
        assert st[-1]['released'] == ['pin released', 'penalty released']
        assert abs(st[-1]['H'] - st[-1]['E_dav']) <= 1e-7
        z = np.load(os.path.join(out, st[-1]['full_file']))
        assert z['green'].shape == (2, 4, 4, 3) and z['column_density'].shape == (4, 4, 3)
        assert z['pair'].shape == (7, 7, 3) and list(z['bond_dir']) == ['x']*3 + ['y']*4
        assert np.isfinite(st[-1]['I_y']) and np.isfinite(st[-1]['kprime'])


if __name__ == '__main__':
    import sys
    import time
    names = [n for n in sorted(globals()) if n.startswith('test_')]
    failed = []
    for n in names:
        t0 = time.time()
        try:
            globals()[n]()
            print(f'PASS {n} ({time.time() - t0:.1f} s)', flush=True)
        except Exception as e:                                          # report every test, then fail
            failed.append(n)
            print(f'FAIL {n} ({time.time() - t0:.1f} s): {type(e).__name__}: {e}', flush=True)
    print(f'{len(names) - len(failed)}/{len(names)} passed', flush=True)
    sys.exit(1 if failed else 0)
