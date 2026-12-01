#!/usr/bin/env python3
"""Cluster-only CPU regression using check24's smallest existing case.

This performs a numerical DMRG calculation and several full measurements.
"""
import os, json
from pathlib import Path
import struct
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import edc_su2_sym as native
import su2_far as sf
from torus_layers import kagome_torus


def identical(a, b, path='result'):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            identical(a[k], b[k], path+'.'+str(k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            identical(x, y, path+f'[{i}]')
    elif isinstance(a, float):
        assert isinstance(b, float) and struct.pack('!d', a) == struct.pack('!d', b), (path, a, b)
    else:
        assert a == b, (path, a, b)


def physics(rec):
    return {k: v for k, v in rec.items() if k not in
            ('timings', 'memory', 'zipper_steps', 'profile')}


def main():
    # This is the first D=12 case, with the same schedule, in check24.py.
    lat = kagome_torus(2, 4, 0, ed=sf.ed)
    E, engine, _, _ = sf.run(lat, 12, 0, 0, sweeps=6, extra=4, gpu=False, log=print)
    state = dict(c=2, L=4, t=0, S2=0, K=0, D=12, E=E,
                 T=engine.T, Dims=engine.D, labels=engine.labels)
    # Compare to the actual pre-change implementation, not just a new-code toggle.
    orig = os.environ.get('SU2_ORIGINAL')          # a copy of b7af4b0:edc_su2_sym.py where the tree is not a git checkout
    source = open(orig).read() if orig else subprocess.check_output(['git', '-C', str(ROOT), 'show', 'b7af4b0:edc_su2_sym.py'], text=True)
    original = types.ModuleType('su2_perf_original')
    original.__file__ = str(ROOT/'edc_su2_sym.py')
    exec(compile(source, original.__file__, 'exec'), original.__dict__)
    base = original.measure(state, device='cpu', log=None)
    unchanged = native.measure(state, device='cpu', log=None, cache=False, deferred_reads=False)
    identical(physics(base), physics(unchanged), 'original')
    print('PASS original baseline', flush=True)
    for name, options in (
        ('cache', dict(cache=True, deferred_reads=False)),
        ('deferred_reads', dict(cache=False, deferred_reads=True)),
        ('cache_and_deferred', dict(cache=True, deferred_reads=True)),
        ('profile', dict(profile=True)),
        ('profile_sync', dict(profile=True, profile_sync=True)),
    ):
        result = native.measure(state, device='cpu', log=None, **options)
        identical(physics(base), physics(result), name)
        print('PASS', name, flush=True)
    value = native.measure(state, device='cpu', log=None, cut_check='value')
    for name in ('norm', 'norm_imag', 'expect', 'expect_imag', 'H_zipper', 'H_zipper_imag',
                 'HT', 'HT_imag', 'w_plus', 'w_minus', 'class_weights'):
        identical(base[name], value[name], 'value.'+name)
    for name in ('H', 'HT'):
        assert value['precision'][name]['cut_check'] == 'not run'
        assert value['precision'][name]['alternate'] is None
        assert value['precision'][name]['delta'] is None
    assert value['checks']['energy_reconstruction']['pass'] is None
    assert value['all_checks_pass'] is not True
    assert value['E_plus'] is value['E_minus'] is None
    print('PASS cut_check=value', flush=True)
    print('BATCHING not implemented: inspect cluster GEMM profile first', flush=True)
    result = native.measure(state, device='cpu', log=None, profile=True, profile_sync=True)
    print('pair step calls GEMMs flops accumulations seconds flop/s mnk_decades')
    for pair, data in result['profile']['pairs'].items():
        for step, stats in data['steps'].items():
            print(pair, step, stats['calls'], stats['gemms'], stats['flops'],
                  stats['out_accumulations'], stats['wall_seconds'], stats['flops_per_second'],
                  json.dumps(stats['mnk_decades'], sort_keys=True))
    print('PASS host performance regression', flush=True)


if __name__ == '__main__':
    main()
