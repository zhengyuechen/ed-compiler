#!/usr/bin/env python3
"""bench/ftlm/thermo_run.py --engine: the layout engine gives the same blocks and the same lowest level per block as the sub
engine, and the FTLM sum rule (total weight 2^N) holds exactly; --seed changes the start vectors and nothing else;
--real-form holds complex blocks in their real form with the same levels, weights and lowest levels.
Triangular 12 sites (2,2),(-2,4), alpha 0.6, every block by Lanczos (--dense 0), CPU, well under a minute."""
import os, subprocess, sys, tempfile, json, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'bench', 'ftlm'))
import thermo_post as TP

ARGS = ['triangular', '2,2,-2,4', '1', '--alpha', '0.6', '--device', 'cpu', '--dense', '0', '--NL', '400']


def run(work, name, extra):
    out = os.path.join(work, name + '.jsonl')
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src'))
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bench', 'ftlm', 'thermo_run.py')] + ARGS + ['--out', out] + extra,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


with tempfile.TemporaryDirectory() as work:
    fs, fl, fl1 = run(work, 'sub', ['--engine', 'sub']), run(work, 'lay', ['--engine', 'layout']), run(work, 'lay1', ['--engine', 'layout', '--seed', '1'])
    frf = run(work, 'layrf', ['--engine', 'layout', '--real-form'])
    recs = {}
    for f in (fs, fl, fl1, frf):
        recs[f] = {(r['nup'], r['block']): r for r in map(json.loads, open(f))}
    assert set(recs[fs]) == set(recs[fl]) == set(recs[fl1]) == set(recs[frf])
    nrf = sum(1 for r in recs[frf].values() if r.get('real_form'))
    assert nrf > 0, 'no block in real form'
    for key, a in recs[fs].items():
        b = recs[frf][key]
        assert (a['dim'], a['mult']) == (b['dim'], b['mult']), ('real form', key)
        if b.get('real_form'):
            assert b['rows'] <= b['dim'], key
    used = {r.get('engine') for r in recs[fl].values() if r['dim']}
    assert used == {'layout'}, f'engines used with --engine layout: {used}'
    for key, a in recs[fs].items():
        b, c = recs[fl][key], recs[fl1][key]
        assert (a['dim'], a['mult']) == (b['dim'], b['mult']) == (c['dim'], c['mult']), key
        assert c.get('seed') == 1 and 'seed' not in b, key
    d = {f: TP.load([f]) for f in (fs, fl, fl1, frf)}
    s = {f: d[f].summary() for f in d}
    for f in d:
        assert abs(s[f]['ln_total_weight_per_site'] - math.log(2)) < 1e-12, (f, s[f]['ln_total_weight_per_site'])
    for M, E in s[fs]['E_min_by_M'].items():
        assert all(abs(E - s[f]['E_min_by_M'][M]) < 1e-9 for f in (fl, fl1, frf)), (M, E)
    same = all(recs[fl][k]['alphas'] == recs[fl1][k]['alphas'] for k in recs[fl] if 'alphas' in recs[fl][k])
    assert not same, '--seed 1 gave the same Lanczos chains as the default'
print(f'test_thermo_engine: ok ({nrf} blocks in real form)')
