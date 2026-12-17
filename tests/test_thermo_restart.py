"""Small production-driver checks of FTLM restart and aggregation. Optional argument: gpu."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import fcntl

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / 'bench' / 'ftlm'
sys.path.insert(0, str(FT))
import thermo_post as tp
from recover_checkpoint import recover
from thermo_records import digest, stream_origin

device = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
base = [sys.executable, str(FT / 'thermo_run.py'), 'kagome', '2,0,0,2', '1',
        '--nosym', '--nup', '7:7', '--R', '0:2', '--NL', '20', '--dense', '0', '--device', device,
        '--engine', 'sub', '--seed', '1', '--alpha', '0.6']


def run(path, *options, reject=''):
    before = path.read_bytes() if path.exists() else None
    p = subprocess.run(base + ['--out', str(path), *options], text=True, capture_output=True)
    if reject:
        assert p.returncode and reject in p.stderr, p.stderr
        assert before == path.read_bytes()
        print('refused', options, reject, 'unchanged')
    else:
        assert p.returncode == 0 and 'part finished' in p.stderr, p.stderr
        return [json.loads(row) for row in path.read_text().splitlines()]


def refuse(paths, reason):
    try:
        tp.load(paths, allow_missing=True)
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError((paths, reason))


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    p = d / 'original'
    row, = run(p)
    assert (row['dim'], row['R'], row['NL'], row['engine']) == (792, 2, 20, 'sub')
    assert row['run']['device'] == device
    assert row['stream_start'] == (100000*7 + 10000000)*64
    long_run = dict(row['run'], schedule=[[0, 128]])
    assert stream_origin(long_run, 7, 1) - stream_origin(long_run, 7, 0) == 128
    long_rows = run(d/'long', '--nup', '6:6', '--NL', '2', '--R', '0:66')
    lo, hi = sorted(r['stream_start'] for r in long_rows)
    assert hi - lo == 66
    assert all(len(r['alphas']) == 66 for r in long_rows)
    try:
        tp.load([p])
    except tp.IncompleteTrace as error:
        assert isinstance(error, AssertionError)
    else:
        raise AssertionError('incomplete trace accepted')
    before = p.read_bytes()
    assert run(p, '--part', '0/2', '--max-seconds', '10') == [row] and p.read_bytes() == before
    for flag, val in [('--seed','2'), ('--alpha','0.8'), ('--NL','21'), ('--R','0:3'),
                      ('--dense','900'), ('--engine','auto'), ('--disorder','0.1')]:
        run(p, flag, val, reject='incompatible FTLM run')
    for name, flag, val in [('seed', '--seed', '2'), ('alpha', '--alpha', '0.8')]:
        new, = run(d / name, flag, val)
        assert new['alphas'] != row['alphas']
        print(name, 'first coefficients:', row['alphas'][0][0], new['alphas'][0][0])
        refuse([p, d / name], 'incompatible FTLM run')
    params = d / 'params'
    params.write_text('0 1 0.25\n')
    run(d / 'file', '--zz', str(params))
    params.write_text('0 1 0.50\n')
    run(d / 'file', '--zz', str(params), reject='incompatible FTLM run')
    assert len(run(p, '--nup', '7:8')) == 2
    second = d / 'second'
    run(second, '--nup', '9:9')
    assert len(tp.load([p, second], allow_missing=True).recs) == 3
    with p.open('a') as locked:
        fcntl.flock(locked, fcntl.LOCK_EX)
        run(p, reject='another writer')
    bad = d / 'bad'
    bad.write_bytes(before[:-5])
    run(bad, reject='unterminated checkpoint')
    bad.write_text(json.dumps(dict(row, dim=700))+'\n')
    run(bad, reject='checksum mismatch')
    refuse([bad], 'checksum mismatch')
    refuse([p, p], 'duplicate FTLM block')
    cut = d / 'cut'
    cut.write_bytes(before + b'{"x":"\xf0')
    saved = cut.read_bytes()
    fixed = d / 'fixed'
    assert recover(cut, fixed)['verified_records'] == 1
    assert cut.read_bytes() == saved and fixed.read_bytes() == before
    assert run(fixed, '--nup', '7:8') == [row, json.loads(fixed.read_text().splitlines()[1])]
    assert len(fixed.read_text().splitlines()) == 2
    for changes in [dict(stream_start=0), dict(R=1), dict(seed=9), dict(betas=[]), dict(nup=0)]:
        changed = dict(row, **changes)
        changed.pop('sha256')
        changed['sha256'] = digest(changed)
        bad.write_text(json.dumps(changed)+'\n')
        refuse([bad], '')
    draw = d / 'draw'
    run(draw, '--disorder', '0.1')
    for flag in ['--draw', '--draw-seed']:
        run(draw, '--disorder', '0.1', flag, '3', reject='incompatible FTLM run')
    legacy = {k:v for k,v in row.items() if k not in ('run','sha256')}
    bad.write_text(json.dumps(legacy)+'\n')
    run(bad, reject='legacy FTLM output')
    assert tp.load([bad], allow_missing=True).run is None
    refuse([bad, second], 'incompatible FTLM run')
    bad.write_text(bad.read_text()+json.dumps(dict(legacy, dim=700))+'\n')
    refuse([bad], 'conflicting FTLM block')
print('test_thermo_restart: ok', device)
